"""Runs the publisher's DeepSeek V4.1 code on the CPU over a TUFF model folder.

The publisher's `inference/` folder (model.py, engram.py) is imported as it is.
Its kernels are CUDA only, so this file supplies the same operations in
PyTorch, in FP32, and reads weights from the model folder as they are needed.
That makes it slow and small: the released model runs in a few GB.

  python3 Scripts/deepseek_reference.py PUBLISHER_INFERENCE_DIR MODEL.gturbo TOKENS.json OUT.json

TOKENS.json holds {"tokens": [...], "positions": [...]}; OUT.json gets the ten
largest logits at those positions, or all of them for the toy. `--toy` uses
the test model's shape (DeepSeekToySynthetic) instead of the released one, and
`--layers DIR` also saves the four streams and their mix after every layer.
"""
import argparse, json, os, struct, sys, types

import numpy as np
import torch
import torch.nn.functional as F

TOY = dict(
    vocab_size=64, dim=128, moe_inter_dim=128, n_layers=8, n_mtp_layers=0, n_heads=8,
    n_routed_experts=12, n_activated_experts=3, route_scale=1.5, swiglu_limit=1.5, q_lora_rank=128,
    head_dim=64, rope_head_dim=16, o_groups=4, o_lora_rank=32, window_size=8,
    compress_ratios=(0, 0, 2, 2, 2, 1, 1, 1), kv_source_layers=(2, 5), index_source_layers=(2, 4, 5, 7),
    compress_rope_theta=160000.0, original_seq_len=64, rope_factor=16, index_n_heads=4, index_head_dim=32,
    index_topk=8, candidate_source_layer=5, candidate_topk_blocks=4, candidate_block_size=4,
    engram_layer_ids=(1, 3), engram_num_embeddings=(384, 552), engram_max_ngram_size=4, engram_vocab_size=50,
    engram_n_heads=2, engram_head_dim=64, engram_compressed_vocab_size=60)


# MARK: rounding

def round_e4m3(v):
    exponent = torch.floor(torch.log2(v.abs().clamp_min(2.0 ** -20))).clamp_min(-6)
    # log2 can land a hair off a power of two; the value decides.
    exponent = torch.where(v.abs() >= torch.exp2(exponent + 1), exponent + 1, exponent)
    step = torch.exp2(exponent - 3)
    return torch.round(v / step) * step


def round_e2m1(v):
    exponent = torch.floor(torch.log2(v.abs().clamp_min(2.0 ** -20))).clamp_min(0)
    exponent = torch.where(v.abs() >= torch.exp2(exponent + 1), exponent + 1, exponent)
    step = torch.exp2(exponent - 1)
    return torch.round(v / step) * step


def ceil_pow2(x):
    mantissa, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), torch.where(mantissa == 0.5, exponent - 1, exponent))


def act_quant(x, block_size=32, scale_fmt=None, scale_dtype=None, inplace=False):
    g = x.unflatten(-1, (-1, block_size))
    s = ceil_pow2(g.abs().amax(-1, keepdim=True).clamp_min(1e-4) * (1 / 448.0))
    y = (round_e4m3((g / s).clamp(-448, 448)) * s).flatten(-2)
    if not inplace:
        return y
    return x.copy_(y)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=None):
    assert inplace
    g = x.unflatten(-1, (-1, block_size))
    peak = g.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        s = round_e4m3(peak.clamp_min(6 * 2.0 ** -9) / 6)
    else:
        s = ceil_pow2(peak.clamp_min(6 * 2.0 ** -126) * (1 / 6.0))
    return x.copy_((round_e2m1((g / s).clamp(-6, 6)) * s).flatten(-2))


# MARK: the publisher's other kernels

def hc_split_sinkhorn(mixes, scale, base, hc=4, iterations=20, eps=1e-6):
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = (mixes[..., 2 * hc:] * scale[2] + base[2 * hc:]).unflatten(-1, (hc, hc)).softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def sparse_attn(q, kv, sink, idxs, scale):
    out = torch.empty_like(q)
    for row in range(q.size(1)):
        at = idxs[0, row]
        rows = kv[0, at[at >= 0].long()]
        logits = torch.cat([q[0, row] @ rows.T * scale, sink[:, None]], -1)
        out[0, row] = logits.softmax(-1)[:, :-1] @ rows
    return out


def topk(x, k, dim=-1, sorted=True):
    """Index scores tie, often at zero, and PyTorch leaves open which position
    wins. The earlier one does here, as in the runner."""
    values, indices = torch.sort(x, dim=dim, descending=True, stable=True)
    return torch.return_types.topk((values.narrow(dim, 0, k), indices.narrow(dim, 0, k)))


# MARK: weights

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
_codes = torch.arange(256)
_exponent, _mantissa = _codes >> 3 & 15, (_codes & 7).float()
E4M3 = torch.where(_codes >= 128, -1.0, 1.0) * torch.where(
    _exponent == 0, _mantissa * 2.0 ** -9, (8 + _mantissa) * torch.exp2(_exponent.float() - 10))


class Quantized:
    """An MXFP8 or MXFP4 matrix, decoded each time it is used."""

    def __init__(self, codes, scales, shape, bits):
        self.codes, self.scales, self.shape, self.bits = codes, scales, shape, bits

    def tensor(self):
        codes = torch.from_numpy(np.array(self.codes)).long()
        if self.bits == 4:
            values = E2M1[torch.stack([codes & 15, codes >> 4], -1).flatten()]
        else:
            values = E4M3[codes]
        scales = torch.exp2(torch.from_numpy(np.array(self.scales)).float() - 127)
        return (values.view(-1, 32) * scales[:, None]).view(self.shape)

    def view(self, *shape):
        return self.tensor().view(*shape)


def linear(x, weight, bias=None):
    if isinstance(weight, Quantized):
        return F.linear(act_quant(x), weight.tensor())
    return F.linear(x, weight.to(x.dtype))


class Pack:
    def __init__(self, path):
        self.path = path
        self.data = np.memmap(os.path.join(path, "model_weights.bin"), np.uint8, "r")
        self.entries = {}
        for i in range(struct.unpack_from("<Q", self.data, 16)[0]):
            at = 24 + 72 * i
            name, length, dtype = struct.unpack_from("<IHB", self.data, at)
            offset, size = struct.unpack_from("<QQ", self.data, at + 8)
            shape = [d for d in struct.unpack_from("<4I", self.data, at + 24) if d]
            scale, scale_size = struct.unpack_from("<QQ", self.data, at + 40)
            self.entries[bytes(self.data[name:name + length]).decode()] = (dtype, shape, offset, size, scale, scale_size)
        with open(os.path.join(path, "packed_experts/layout.json")) as f:
            layout = json.load(f)
        self.experts = [[(e["offset"], e["tensors"]) for e in sorted(l["experts"], key=lambda e: e["expert"])]
                        for l in layout["layers"]]
        self.expert_files = [np.memmap(os.path.join(path, "packed_experts", l["file"]), np.uint8, "r")
                             for l in layout["layers"]]
        with open(os.path.join(path, "manifest.json")) as f:
            self.table = json.load(f)["ngramTable"]
        self.table_file = np.memmap(os.path.join(path, self.table["file"]), np.uint8, "r")

    def bf16(self, raw):
        return torch.from_numpy((np.array(raw).view(np.uint16).astype(np.uint32) << 16).view(np.float32))

    def get(self, name):
        dtype, shape, offset, size, scale, scale_size = self.entries[name]
        raw = self.data[offset:offset + size]
        if dtype == 0:
            return Quantized(raw, self.data[scale:scale + scale_size], shape, 8)
        return (self.bf16(raw) if dtype == 1 else torch.from_numpy(np.array(raw).view(np.float32))).view(shape)

    def rows(self, name, index):
        """Some rows of a BF16 matrix."""
        _, shape, offset, _, _, _ = self.entries[name]
        return torch.stack([self.bf16(self.data[offset + r * shape[1] * 2:offset + (r + 1) * shape[1] * 2]) for r in index])

    def expert(self, layer, expert, role):
        base, tensors = self.experts[layer][expert]
        def part(name):
            at = base + tensors[name]["offset"]
            return self.expert_files[layer][at:at + tensors[name]["size"]]
        return Quantized(part(role), part(role + "_scales"), tensors[role]["shape"], 4)

    def engram(self, shard, index):
        shard, width = self.table["shards"][shard], self.table["rowWidth"]
        def rows(key, size):
            return np.stack([self.table_file[shard[key] + r * size:shard[key] + (r + 1) * size] for r in index])
        codes = rows("weightOffset", width // 2)
        codes = torch.from_numpy(np.stack([codes & 15, codes >> 4], -1)).float().view(len(index), -1, 32)
        scales, biases = (self.bf16(rows(k, width // 16)).view(len(index), -1, 1) for k in ("scaleOffset", "biasOffset"))
        return (codes * scales + biases).view(len(index), -1)


# MARK: the model

def build(publisher, pack, args, max_seq_len, token_map):
    # Newer PyTorch has these; the code below never stores anything in them.
    torch.float8_e8m0fnu, torch.float4_e2m1fn_x2 = torch.float8_e5m2, torch.float8_e5m2fnuz
    shim = types.ModuleType("kernel")
    shim.__dict__.update(act_quant=act_quant, fp4_act_quant=fp4_act_quant, hc_split_sinkhorn=hc_split_sinkhorn,
                         sparse_attn=sparse_attn, fp4_gemm=None, fp8_gemm=None)
    images = types.ModuleType("image_processor")
    images.__dict__.update(IMAGE=0, IMAGE_START=0, IMAGE_END=0, IMAGE_NEW_LINE=0)
    vision = types.ModuleType("vision")
    vision.__dict__.update(ViT=None, Aligner=None)
    sys.modules.update(kernel=shim, image_processor=images, vision=vision)
    sys.path.insert(0, publisher)
    import engram, model
    model.linear = linear
    torch.Tensor.topk = topk
    model.sample = lambda logits, temperature=1.0: logits.argmax(-1)
    if token_map is not None:
        engram.build_compressed_token_map = lambda tokenizer: (token_map, len(set(token_map)))
        tokenizer = None
    else:
        from transformers import PreTrainedTokenizerFast
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=os.path.join(pack.path, "tokenizer", "tokenizer.json"))

    args = model.ModelArgs(**{**args, "max_batch_size": 1, "max_seq_len": max_seq_len, "dtype": "bf16",
                              "expert_dtype": None, "n_mtp_layers": 0, "dspark_block_size": 0,
                              "dspark_target_layer_ids": (), "vision_n_layers": 0})
    hash_state = model.NgramHashState
    model.NgramHashState = lambda *a: None
    with torch.device("meta"):
        net = model.Transformer(args)
    # Cached while tensors had no storage.
    model.precompute_freqs_cis.cache_clear()
    net.engram_hash = hash_state(args, net.engram_layout, tokenizer)

    prefix = "language_model.model."
    def load(module, name):
        for leaf in list(module._parameters):
            if module._parameters[leaf] is None:
                continue
            del module._parameters[leaf]
            setattr(module, leaf, pack.get(name + leaf))
        for leaf, buffer in list(module._buffers.items()):
            if buffer is not None and leaf != "freqs_cis":
                module._buffers[leaf] = torch.full(buffer.shape, -torch.inf) if leaf == "score_state" \
                    else torch.zeros(buffer.shape)
        for child_name, child in module._modules.items():
            if child is not None and child_name != "experts" and not (child_name == "embed"):
                load(child, name + child_name + ".")

    net.embed.forward = lambda ids: pack.rows(prefix + "embed_tokens.weight", ids[0].tolist())[None]
    net.norm.weight = None
    del net.norm._parameters["weight"]
    net.norm.weight = pack.get(prefix + "norm.weight")
    vocab = args.vocab_size
    def head(x, full_logits=True):
        return torch.cat([x @ pack.rows("language_model.lm_head.weight", range(a, min(a + 4096, vocab))).T
                          for a in range(0, vocab, 4096)], -1)
    net.head.forward = head
    for number, layer in enumerate(net.layers):
        load(layer, f"{prefix}layers.{number}.")
        attention = layer.attn
        original, theta = (args.original_seq_len, args.compress_rope_theta) if attention.compress_ratio \
            else (0, args.rope_theta)
        attention.freqs_cis = model.precompute_freqs_cis(
            args.rope_head_dim, max_seq_len, original, theta, args.rope_factor, args.beta_fast, args.beta_slow)
        if layer.engram is not None:
            shard = args.engram_layer_ids.index(number)
            def lookup(ids, shard=shard):
                flat = ids.flatten().tolist()
                return pack.engram(shard, flat).view(*ids.shape, -1)
            layer.engram.embed.forward = lookup
        for index, expert in enumerate(layer.ffn.experts):
            for leaf, role in (("w1", "gate"), ("w2", "down"), ("w3", "up")):
                matrix = getattr(expert, leaf)
                del matrix._parameters["weight"]
                matrix.weight = pack.expert(number, index, role)
    return net


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("publisher")
    parser.add_argument("pack")
    parser.add_argument("tokens")
    parser.add_argument("out")
    parser.add_argument("--toy", action="store_true")
    parser.add_argument("--layers")
    options = parser.parse_args()
    with open(options.tokens) as f:
        request = json.load(f)
    if options.toy:
        args, token_map = TOY, [i % 60 for i in range(64)]
    else:
        with open(os.path.join(options.publisher, "config.json")) as f:
            args, token_map = json.load(f), None
        args = {k: tuple(v) if isinstance(v, list) else v for k, v in args.items()}
    tokens = request["tokens"]
    net = build(options.publisher, Pack(options.pack), args, max(len(tokens), 8), token_map)
    for number, layer in enumerate(net.layers):
        def hook(module, inputs, output, number=number):
            print("layer", number, file=sys.stderr, flush=True)
            if options.layers:
                os.makedirs(options.layers, exist_ok=True)
                output[0][0].float().numpy().tofile(os.path.join(options.layers, f"{number}.f32"))
                # The next block's input is folded with these.
                output[1][0].float().numpy().tofile(os.path.join(options.layers, f"{number}.mix.f32"))
        layer.register_forward_hook(hook)
    with torch.inference_mode():
        _, logits, _ = net(torch.tensor([tokens]), 0)
    rows = [logits[0, p].float() for p in request["positions"]]
    if options.toy:
        answers = {"logits": [[round(v, 4) for v in row.tolist()] for row in rows]}
    else:
        tops = [torch.topk(row, 10) for row in rows]
        answers = {"top_ids": [top[1].tolist() for top in tops],
                   "top_logits": [[round(v, 4) for v in top[0].tolist()] for top in tops]}
    with open(options.out, "w") as f:
        json.dump({"tokens": tokens, "positions": request["positions"], **answers}, f)


if __name__ == "__main__":
    main()
