#!/usr/bin/env python3
"""Convert a Google Gemma 4 MTP drafter (google/gemma-4-*-it-assistant) to the
4-bit file TUFF reads from <model>.mtp/head.safetensors next to the model's
.gturbo folder.

Projections and the drafter's tied output embedding become MLX 4-bit affine
(group 32, BF16-exact scales and biases stored as F16). Norm weights and layer
scalars are stored as F32 multipliers. The centroid tables are dropped: TUFF
takes the argmax over the full output embedding.

usage: convert_gemma_drafter.py SOURCE REVISION OUT.safetensors
SOURCE is a Hugging Face repo (google/gemma-4-E2B-it-assistant) or a local
folder holding model.safetensors and config.json (REVISION is then a label).
"""
import json, os, struct, sys, urllib.request
import numpy as np

source, rev, out = sys.argv[1:4]
group = 32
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
    if rng: req.add_header("Range", "bytes=%d-%d" % rng)
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()

config = json.loads(get("config.json"))
text = config["text_config"]
assert config["model_type"] in ("gemma4_assistant", "gemma4_unified_assistant"), config["model_type"]
layers = text["num_hidden_layers"]

n = struct.unpack("<Q", get("model.safetensors", (0, 7)))[0]
header = json.loads(get("model.safetensors", (8, 7 + n)))

def tensor(name):
    meta = header[name]
    a, b = meta["data_offsets"]
    raw = get("model.safetensors", (8 + n + a, 8 + n + b - 1))
    assert meta["dtype"] == "BF16", (name, meta["dtype"])
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).reshape(meta["shape"])

def quantize(w):
    rows, cols = w.shape
    g = w.reshape(rows, cols // group, group)
    lo = g.min(axis=2, keepdims=True); hi = g.max(axis=2, keepdims=True)
    scale = (hi - lo) / 15.0
    # Round scale and bias to FP16 first, as they are stored. A constant
    # group gets scale 1 and all-zero codes.
    scale16 = scale.astype(np.float16).astype(np.float32)
    scale16 = np.where(scale16 == 0, 1.0, scale16)
    bias16 = lo.astype(np.float16).astype(np.float32)
    codes = np.clip(np.rint((g - bias16) / scale16), 0, 15).astype(np.uint32).reshape(rows, cols)
    packed = np.zeros((rows, cols // 8), dtype=np.uint32)
    for i in range(8):
        packed |= codes[:, i::8] << (4 * i)
    return packed, scale16.reshape(rows, -1).astype(np.float16), bias16.reshape(rows, -1).astype(np.float16)

outputs = {}
def linear(src, dst):
    p, s, b = quantize(tensor(src))
    outputs[dst + ".weight"] = p; outputs[dst + ".scales"] = s; outputs[dst + ".biases"] = b
    print(dst, header[src]["shape"], file=sys.stderr)

def vector(src, dst):
    outputs[dst + ".weight"] = tensor(src).astype(np.float32)

linear("pre_projection.weight", "pre_projection")
linear("post_projection.weight", "post_projection")
linear("model.embed_tokens.weight", "embed_tokens")
vector("model.norm.weight", "norm")
for i in range(layers):
    s, d = f"model.layers.{i}.", f"layers.{i}."
    for name in ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        linear(s + name + ".weight", d + name.split(".")[1])
    for name in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                 "post_feedforward_layernorm", "self_attn.q_norm", "layer_scalar"):
        vector(s + name + ("" if name == "layer_scalar" else ".weight"), d + name.split(".")[-1])

metadata = {
    "format": "mlx", "group_size": str(group), "bits": "4", "source": f"{source}@{rev}",
    "architecture": "gemma4_assistant",
    "backbone_hidden_size": str(config["backbone_hidden_size"]),
    "hidden_size": str(text["hidden_size"]),
    "intermediate_size": str(text["intermediate_size"]),
    "num_attention_heads": str(text["num_attention_heads"]),
    "head_dim": str(text["head_dim"]),
    "global_head_dim": str(text["global_head_dim"]),
    "layer_types": ",".join(text["layer_types"]),
    "rms_norm_eps": str(text["rms_norm_eps"]),
    "vocab_size": str(text["vocab_size"]),
}
dt = {np.dtype(np.uint32): "U32", np.dtype(np.float16): "F16", np.dtype(np.float32): "F32"}
head, blobs, off = {"__metadata__": metadata}, [], 0
for k in sorted(outputs):
    a = np.ascontiguousarray(outputs[k]); raw = a.tobytes()
    head[k] = {"dtype": dt[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
    blobs.append(raw); off += len(raw)
h = json.dumps(head).encode(); h += b" " * ((8 - len(h) % 8) % 8)
with open(out, "wb") as f:
    f.write(struct.pack("<Q", len(h))); f.write(h)
    for raw in blobs: f.write(raw)
print("wrote", out, off, "bytes", file=sys.stderr)
