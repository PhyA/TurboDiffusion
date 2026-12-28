"""Install H3 channel-wise W8A8 projections on CPU before device placement."""
from hashlib import sha256
from pathlib import Path

import torch
from safetensors import safe_open

from turbodiffusion.ops.channel_int8 import ChannelInt8Linear
from turbodiffusion.ops.core import Int8Linear


_REVISION = "60266aa6c44e2ff371bc6aa89af8437ed9494507"


def _check_checkpoint(reader, fmt, layers):
    meta = reader.metadata() or {}
    expected = {
        "format": fmt,
        "source_revision": _REVISION,
        "weights": "int8:symmetric:output_channel",
        "activations": "int8:symmetric:dynamic_token",
        "qrange": "[-127,127]",
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"{fmt}: expected {key}={value}, got {meta.get(key)!r}")
    if len(reader.keys()) != 4 * layers:
        raise ValueError(f"{fmt}: expected {4 * layers} tensors")
    return meta


def _projection(reader, key, old, backend):
    if not isinstance(old, Int8Linear) or old.bias is not None:
        raise ValueError(f"{key}: expected a bias-free blockwise Int8Linear")
    n, k = old.out_features, old.in_features
    if old.int8_weight.device.type != "cpu" or old.scale.device.type != "cpu":
        raise ValueError(f"{key}: load the blockwise checkpoint on CPU first")
    if (old.int8_weight.shape != (n, k) or old.int8_weight.dtype != torch.int8
            or old.scale.shape != (n // 128, k // 128) or old.scale.dtype != torch.float32):
        raise ValueError(f"{key}: incompatible blockwise weight or scale")
    weight = reader.get_tensor(key + ".weight")
    scale = reader.get_tensor(key + ".weight_scale")
    if weight.shape != (n, k) or scale.shape != (n, 1):
        raise ValueError(f"{key}: expected weight {(n, k)} and scale {(n, 1)}")
    layer = ChannelInt8Linear(weight, scale, backend=backend)
    layer.in_features, layer.out_features = k, n
    layer.bias = None
    return layer.eval()


@torch.no_grad()
def install_channel_int8(model, mlp_path: str | Path, qo_path: str | Path,
                         *, backend: str = "lightop") -> int:
    """Replace the four main projections per block only after both files validate."""
    if backend not in ("lightop", "triton"):
        raise ValueError(f"Unsupported channel GEMM backend: {backend}")
    layers = len(model.blocks)
    if layers != 50:
        raise ValueError(f"Expected 50 H3 blocks, got {layers}")

    pending = []
    signature = sha256()
    with (
        safe_open(str(mlp_path), framework="pt", device="cpu") as mlp,
        safe_open(str(qo_path), framework="pt", device="cpu") as qo,
    ):
        _check_checkpoint(mlp, "turboh3_mlp_int8_channel_v1", layers)
        meta = _check_checkpoint(qo, "turboh3_dit_attn_channel_w8a8", layers)
        if (meta.get("source_repo") != "TurboDiffusion/TurboH3-FL2VA-I2VA"
                or meta.get("source_kind") != "bf16"):
            raise ValueError("Expected QKV/O converted from the original BF16 model")

        for i, block in enumerate(model.blocks):
            for name, alias in (("fc1", "w1"), ("fc2", "w2")):
                key = f"blocks.{i}.mlp.{name}"
                layer = _projection(mlp, key, getattr(block.mlp, name), backend)
                pending.append((block.mlp, name, alias, layer))

            for name in ("qkv_proj", "out_proj"):
                key = f"blocks.{i}.attn.{name}"
                old = getattr(block.attn, name)
                layer = _projection(qo, key, old, backend)
                # Match the converter's order and sample one code per 128x128 block.
                signature.update(key.encode())
                signature.update(old.scale.contiguous().numpy().tobytes())
                signature.update(old.int8_weight[::128, ::128].contiguous().numpy().tobytes())
                pending.append((block.attn, name, None, layer))

        if signature.hexdigest() != meta.get("block_signature"):
            raise ValueError("QKV/O checkpoint does not match the loaded W8A8 model")

    for parent, name, alias, layer in pending:
        setattr(parent, name, layer)
        if alias is not None:
            setattr(parent, alias, layer)
    return len(pending)
