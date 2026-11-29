"""Hand-written quantisation primitives (no compression libraries are used).

* pack_bits / unpack_bits : real N-bit packing into uint8 so in-memory bytes shrink.
* weight_qparams / quantize_weight : per-channel (or per-tensor) asymmetric uniform quantiser.
* fake_quant_act : static-range asymmetric activation quantiser with straight-through gradient.
"""
import torch


# --------------------------------------------------------------------------- bit packing
def pack_bits(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes (0 .. 2^bits-1) into a flat uint8 bitstream (LSB first)."""
    q = q.reshape(-1).to(torch.uint8)
    if bits == 8:
        return q.clone()
    shifts = torch.arange(bits, device=q.device, dtype=torch.uint8)
    bitmat = ((q.unsqueeze(1) >> shifts) & 1).reshape(-1)          # (n*bits,)
    pad = (-bitmat.numel()) % 8
    if pad:
        bitmat = torch.cat([bitmat, bitmat.new_zeros(pad)])
    w = (1 << torch.arange(8, device=q.device)).to(torch.int32)
    return (bitmat.view(-1, 8).to(torch.int32) * w).sum(1).to(torch.uint8)


def unpack_bits(packed: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    """Inverse of pack_bits; returns a flat uint8 tensor of `numel` codes."""
    if bits == 8:
        return packed[:numel]
    shifts8 = torch.arange(8, device=packed.device, dtype=torch.uint8)
    bitmat = ((packed.unsqueeze(1) >> shifts8) & 1).reshape(-1)[: numel * bits]
    w = (1 << torch.arange(bits, device=packed.device)).to(torch.int32)
    return (bitmat.view(-1, bits).to(torch.int32) * w).sum(1).to(torch.uint8)


# --------------------------------------------------------------------------- weights
SCALE_MIN = 1e-5  # keeps fp16-stored scales away from underflow


def weight_qparams(w: torch.Tensor, bits: int, per_channel: bool):
    """Asymmetric min/max qparams. Scale is rounded to fp16 (what is stored) so that
    quantisation and dequantisation use exactly the same value. zp is an integer."""
    qmax = 2 ** bits - 1
    if per_channel:
        flat = w.detach().reshape(w.shape[0], -1)
        lo, hi = flat.min(1).values.clamp(max=0), flat.max(1).values.clamp(min=0)
    else:
        lo, hi = w.detach().min().clamp(max=0).reshape(1), w.detach().max().clamp(min=0).reshape(1)
    scale = ((hi - lo) / qmax).clamp(min=SCALE_MIN).half()
    zp = torch.round(-lo / scale.float()).clamp(0, qmax)
    return scale, zp.to(torch.uint8)


def _bshape(w, v):
    return v.reshape(-1, *([1] * (w.dim() - 1))) if v.numel() > 1 else v.reshape(())


def quantize_weight(w, scale, zp, bits):
    """float -> integer codes (uint8, values in [0, 2^bits-1])."""
    s, z = _bshape(w, scale.float()), _bshape(w, zp.float())
    return torch.clamp(torch.round(w / s) + z, 0, 2 ** bits - 1).to(torch.uint8)


def dequantize_weight(q, scale, zp, like_shape):
    s, z = _bshape(q, scale.float()), _bshape(q, zp.float())
    return (q.float() - z) * s


def fake_quant_weight(w, bits, per_channel):
    """Quantise-dequantise with straight-through estimator (used for QAT / PTQ eval)."""
    scale, zp = weight_qparams(w, bits, per_channel)
    q = quantize_weight(w.detach(), scale, zp, bits)
    dq = dequantize_weight(q, scale, zp, w.shape)
    return w + (dq - w).detach()


# --------------------------------------------------------------------------- activations
def act_qparams(lo: float, hi: float, bits: int):
    qmax = 2 ** bits - 1
    scale = max((hi - lo) / qmax, 1e-8)
    return scale, lo


def fake_quant_act(x, lo, scale, bits):
    """Static affine quantiser: returns (dequantised x with STE, integer codes)."""
    qmax = 2 ** bits - 1
    t = torch.clamp((x - lo) / scale, 0, qmax)
    codes = torch.round(t)
    xq = codes * scale + lo
    xc = torch.clamp(x, lo, lo + qmax * scale)
    return xc + (xq - xc).detach(), codes.to(torch.uint8)
