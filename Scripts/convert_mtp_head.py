#!/usr/bin/env python3
"""Fetch only the mtp.* tensors of a Qwen 3.5-family Hugging Face repo and
write them as an MLX 4-bit MTP head in the naming TUFF reads (the layout of
prism-ml's Bonsai head). TUFF loads it from <model>.mtp/head.safetensors next
to the model's .gturbo folder.

usage: convert_mtp_head.py REPO REVISION OUT.safetensors [GROUP]
example: convert_mtp_head.py Qwen/Qwen3.8-27B 37561816e66b5b9153b1b64c10968c18c1e6f4a0 head.safetensors
"""
import json, struct, sys, urllib.request
import numpy as np

repo, rev, out = sys.argv[1:4]
group = int(sys.argv[4]) if len(sys.argv) > 4 else 32
base = f"https://huggingface.co/{repo}/resolve/{rev}/"

def get(url, rng=None):
    req = urllib.request.Request(url, headers={"User-Agent": "tuff-mtp-convert"})
    if rng: req.add_header("Range", "bytes=%d-%d" % rng)
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()

try:
    index = json.loads(get(base + "model.safetensors.index.json"))
    shards = sorted({f for k, f in index["weight_map"].items() if k.startswith("mtp.")})
except Exception:
    shards = ["model.safetensors"]

tensors = {}
for shard in shards:
    n = struct.unpack("<Q", get(base + shard, (0, 7)))[0]
    header = json.loads(get(base + shard, (8, 7 + n)))
    for name, meta in header.items():
        if not name.startswith("mtp."): continue
        a, b = meta["data_offsets"]
        raw = get(base + shard, (8 + n + a, 8 + n + b - 1))
        assert meta["dtype"] == "BF16", (name, meta["dtype"])
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        tensors[name] = u.view(np.float32).reshape(meta["shape"])
        print(name, meta["shape"], file=sys.stderr)

names = {
    "mtp.fc": "nextn.eh_proj",
    "mtp.pre_fc_norm_embedding": "nextn.enorm",
    "mtp.pre_fc_norm_hidden": "nextn.hnorm",
    "mtp.norm": "nextn.shared_head_norm",
    "mtp.layers.0.input_layernorm": "attn_norm",
    "mtp.layers.0.post_attention_layernorm": "post_attention_norm",
    "mtp.layers.0.self_attn.q_proj": "attn_q",
    "mtp.layers.0.self_attn.k_proj": "attn_k",
    "mtp.layers.0.self_attn.v_proj": "attn_v",
    "mtp.layers.0.self_attn.o_proj": "attn_output",
    "mtp.layers.0.self_attn.q_norm": "attn_q_norm",
    "mtp.layers.0.self_attn.k_norm": "attn_k_norm",
    "mtp.layers.0.mlp.gate_proj": "ffn_gate",
    "mtp.layers.0.mlp.up_proj": "ffn_up",
    "mtp.layers.0.mlp.down_proj": "ffn_down",
}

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
for src, dst in names.items():
    w = tensors[src + ".weight"]
    if w.ndim == 2:
        p, s, b = quantize(w)
        outputs[dst + ".weight"] = p; outputs[dst + ".scales"] = s; outputs[dst + ".biases"] = b
    else:
        # Hugging Face stores Qwen 3.5 norms centred at zero; TUFF reads the multiplier.
        outputs[dst + ".weight"] = (w + 1.0).astype(np.float32)
assert len(tensors) == 15, len(tensors)

dt = {np.dtype(np.uint32): "U32", np.dtype(np.float16): "F16", np.dtype(np.float32): "F32"}
header, blobs, off = {"__metadata__": {"format": "mlx", "group_size": str(group), "bits": "4",
                                       "source": f"{repo}@{rev}"}}, [], 0
for k in sorted(outputs):
    a = np.ascontiguousarray(outputs[k]); raw = a.tobytes()
    header[k] = {"dtype": dt[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
    blobs.append(raw); off += len(raw)
h = json.dumps(header).encode(); h += b" " * ((8 - len(h) % 8) % 8)
with open(out, "wb") as f:
    f.write(struct.pack("<Q", len(h))); f.write(h)
    for raw in blobs: f.write(raw)
print("wrote", out, off, "bytes", file=sys.stderr)
