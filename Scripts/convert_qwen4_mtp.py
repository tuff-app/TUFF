#!/usr/bin/env python3
"""Convert the multi-token prediction layer of Qwen/Qwen4-35B-A3B to the file
TUFF reads from <model>.mtp/head.safetensors next to the model's .gturbo
folder.

The head is one full Qwen 4 decoder layer (hyper-connections, QSA indexer,
256-expert MoE with a gated shared expert) plus its input projections and its
own hyper-connection mixer. Tensors keep the upstream names under `mtp.` and
the forms the TUFF runtime uses for the model's own layers:

- projections and hyper-connection matrices: MLX 4-bit affine, group 64,
  BF16 scales and biases;
- the router and the shared-expert gate: 8-bit affine, group 64;
- norms: BF16 as stored upstream (the runtime applies 1 + w where the
  reference does);
- `mtp.layers.0.mlp.experts.packed`: the 256 experts as U8 [256, stride] in
  the per-expert layout of the model's packed_experts files (gate, up, down,
  each followed by its scales and biases).

Only byte ranges of the three shards holding `mtp.*` are downloaded
(about 1.7 GB).

usage: convert_qwen4_mtp.py SOURCE REVISION OUT.safetensors
SOURCE is a Hugging Face repo (Qwen/Qwen4-35B-A3B) or a local folder with the
shards and model.safetensors.index.json.
"""
import json, os, struct, sys, urllib.request
import numpy as np

source, rev, out = sys.argv[1:4]
GROUP = 64
local = os.path.isdir(source)


def get(name, rng=None):
    if local:
        with open(os.path.join(source, name), "rb") as f:
            if rng is None:
                return f.read()
            f.seek(rng[0])
            return f.read(rng[1] - rng[0] + 1)
    req = urllib.request.Request(f"https://huggingface.co/{source}/resolve/{rev}/{name}",
                                 headers={"User-Agent": "tuff-mtp-convert"})
    if rng:
        req.add_header("Range", "bytes=%d-%d" % rng)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                data = r.read()
            if rng is None or len(data) == rng[1] - rng[0] + 1:
                return data
        except OSError:
            if attempt == 4:
                raise
    raise IOError(f"short read of {name} {rng}")


config = json.loads(get("config.json"))["text_config"]
H = config["hidden_size"]
I = config["moe_intermediate_size"]
E = config["num_experts"]
streams = config["hc_count"]
low = config["hc_lowrank"]
assert config.get("mtp_num_hidden_layers", 1) == 1
weight_map = json.loads(get("model.safetensors.index.json"))["weight_map"]
names = sorted(k for k in weight_map if k.startswith("mtp."))

headers = {}
def header(shard):
    if shard not in headers:
        n = struct.unpack("<Q", get(shard, (0, 7)))[0]
        headers[shard] = (8 + n, json.loads(get(shard, (8, 7 + n))))
    return headers[shard]


def meta(name):
    base, h = header(weight_map[name])
    return base, h[name]


def bf16(raw, shape):
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).reshape(shape)


def tensor(name):
    base, m = meta(name)
    assert m["dtype"] == "BF16", (name, m["dtype"])
    a, b = m["data_offsets"]
    return bf16(get(weight_map[name], (base + a, base + b - 1)), m["shape"])


def tensor_slice(name, index):
    """Row `index` of a 3D BF16 tensor, read on its own."""
    base, m = meta(name)
    assert m["dtype"] == "BF16" and len(m["shape"]) == 3, (name, m)
    a, _ = m["data_offsets"]
    inner = m["shape"][1] * m["shape"][2] * 2
    start = base + a + index * inner
    return bf16(get(weight_map[name], (start, start + inner - 1)), m["shape"][1:])


def to_bf16_bits(x):
    """Round-to-nearest-even FP32 to BF16, as uint16."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = u + 0x7FFF + ((u >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def from_bf16_bits(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def quantize(w, bits):
    rows, cols = w.shape
    assert cols % GROUP == 0, w.shape
    levels = (1 << bits) - 1
    g = w.reshape(rows, cols // GROUP, GROUP)
    lo = g.min(axis=2, keepdims=True)
    hi = g.max(axis=2, keepdims=True)
    scale_bits = to_bf16_bits((hi - lo) / levels)
    scale = from_bf16_bits(scale_bits)
    zero = scale == 0
    scale_bits = np.where(zero, to_bf16_bits(np.ones_like(scale)), scale_bits)
    scale = np.where(zero, 1.0, scale)
    bias_bits = to_bf16_bits(lo)
    bias = from_bf16_bits(bias_bits)
    codes = np.clip(np.rint((g - bias) / scale), 0, levels).astype(np.uint32).reshape(rows, cols)
    per = 32 // bits
    packed = np.zeros((rows, cols // per), dtype=np.uint32)
    for i in range(per):
        packed |= codes[:, i::per] << (bits * i)
    return packed, scale_bits.reshape(rows, -1), bias_bits.reshape(rows, -1)


outputs = {}   # name -> (dtype, array)


def linear(name, bits=4, w=None):
    w = tensor(name) if w is None else w
    p, s, b = quantize(w, bits)
    stem = name[: -len(".weight")] if name.endswith(".weight") else name
    outputs[stem + ".weight"] = ("U32", p)
    outputs[stem + ".scales"] = ("BF16", s)
    outputs[stem + ".biases"] = ("BF16", b)
    print(stem, w.shape, f"{bits}-bit", file=sys.stderr)


def vector(name):
    outputs[name] = ("BF16", to_bf16_bits(tensor(name)))


handled = set()
for name in names:
    if ".experts." not in name and len(meta(name)[1]["shape"]) == 1:
        vector(name); handled.add(name)
    elif name.endswith(".mlp.gate.weight") or name.endswith(".shared_expert_gate.weight"):
        linear(name, bits=8); handled.add(name)
    elif ".experts." in name:
        continue
    else:
        linear(name); handled.add(name)

# Experts, one at a time, into the packed_experts layout.
up_name = "mtp.layers.0.mlp.experts.gate_up_proj"
down_name = "mtp.layers.0.mlp.experts.down_proj"
handled |= {up_name, down_name}
assert handled == set(names), set(names) - handled
_, um = meta(up_name)
_, dm = meta(down_name)
assert um["shape"] == [E, 2 * I, H] and dm["shape"] == [E, H, I], (um["shape"], dm["shape"])


def pack_expert(e):
    gate_up = tensor_slice(up_name, e)
    down = tensor_slice(down_name, e)
    parts = []
    for w in (gate_up[:I], gate_up[I:], down):
        p, s, b = quantize(w, 4)
        parts += [p.tobytes(), s.tobytes(), b.tobytes()]
    return b"".join(parts)


first = pack_expert(0)
stride = len(first)
assert stride == 1769472, stride
experts = np.zeros((E, stride), dtype=np.uint8)
experts[0] = np.frombuffer(first, dtype=np.uint8)
for e in range(1, E):
    experts[e] = np.frombuffer(pack_expert(e), dtype=np.uint8)
    if e % 32 == 31:
        print("experts", e + 1, "/", E, file=sys.stderr)
outputs["mtp.layers.0.mlp.experts.packed"] = ("U8", experts)

metadata = {
    "format": "tuff-qwen4-mtp", "source": f"{source}@{rev}",
    "architecture": "qwen4_mtp", "group_size": str(GROUP),
    "hidden_size": str(H), "moe_intermediate_size": str(I), "num_experts": str(E),
    "num_experts_per_tok": str(config["num_experts_per_tok"]),
    "hc_count": str(streams), "hc_lowrank": str(low),
    "num_attention_heads": str(config["num_attention_heads"]),
    "num_key_value_heads": str(config["num_key_value_heads"]),
    "head_dim": str(config["head_dim"]),
    "rope_theta": str(config["mtp"]["rope_theta"]),
    "partial_rotary_factor": str(config.get("partial_rotary_factor",
                                            config.get("rope_parameters", {}).get("partial_rotary_factor", 0.25))),
    "rms_norm_eps": str(config["rms_norm_eps"]),
    "vocab_size": str(config["vocab_size"]),
    "expert_stride": str(stride),
}
head = {"__metadata__": metadata}
off = 0
order = sorted(outputs)
for k in order:
    dt, a = outputs[k]
    size = a.nbytes
    head[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + size]}
    off += size
h = json.dumps(head).encode()
h += b" " * ((8 - len(h) % 8) % 8)
with open(out, "wb") as f:
    f.write(struct.pack("<Q", len(h)))
    f.write(h)
    for k in order:
        f.write(np.ascontiguousarray(outputs[k][1]).tobytes())
print("wrote", out, off, "bytes", file=sys.stderr)
