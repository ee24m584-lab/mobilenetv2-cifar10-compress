"""Turn a trained MobileNet-v2 into a quantised model and account for its in-memory size.

Pipeline: fold BN into conv -> replace every conv/linear by QLayer (quantised weights +
quantised output activation) -> optional calibration / QAT -> freeze (pack to N-bit uint8).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.mobilenetv2 import ConvBNReLU, InvertedResidual
from .quant import (act_qparams, dequantize_weight, fake_quant_act, fake_quant_weight,
                    pack_bits, quantize_weight, unpack_bits, weight_qparams)


class ActQuant(nn.Module):
    """Static-range activation quantiser placed on a layer output.

    modes: 'off' (float passthrough), 'calib' (record ranges), 'quant' (fake quant).
    With `measure=True` the codes are really bit-packed and the packed byte count is
    recorded, so activation memory is measured, not just computed from a formula.
    """

    def __init__(self, bits, pct=100.0):
        super().__init__()
        self.bits, self.pct, self.mode, self.measure = bits, pct, "off", False
        self.register_buffer("lo", torch.zeros(()))
        self.register_buffer("scale", torch.ones(()))
        self._los, self._his = [], []
        self.packed_bytes, self.fp32_bytes, self.numel_last = 0, 0, 0

    def forward(self, x):
        if self.mode == "calib":
            f = x.detach().float().reshape(-1)
            if f.numel() > 2_000_000:
                f = f[torch.randint(0, f.numel(), (2_000_000,), device=f.device)]
            hi = f.max() if self.pct >= 100 else torch.quantile(f, self.pct / 100.0)
            self._los.append(f.min().item())
            self._his.append(hi.item())
            return x
        if self.mode != "quant":
            return x
        xq, codes = fake_quant_act(x, self.lo, self.scale, self.bits)
        if self.measure:
            packed = pack_bits(codes, self.bits)
            per_sample = x.numel() // x.shape[0]
            self.packed_bytes = packed.numel() // x.shape[0] if x.shape[0] > 0 else 0
            self.fp32_bytes, self.numel_last = per_sample * 4, per_sample
            xq = (unpack_bits(packed, self.bits, codes.numel()).float()
                  .reshape(x.shape) * self.scale + self.lo)
        return xq

    def finish_calibration(self):
        lo = sum(self._los) / len(self._los)
        hi = sum(self._his) / len(self._his)
        s, l = act_qparams(lo, hi, self.bits)
        self.lo.fill_(l)
        self.scale.fill_(s)
        self._los, self._his = [], []


class QLayer(nn.Module):
    """Conv/Linear with BN already folded in, quantised weights, optional ReLU6 + ActQuant."""

    def __init__(self, weight, bias, conv_args, relu, w_bits, per_channel, a_bits, pct):
        super().__init__()
        self.weight = nn.Parameter(weight.clone())
        self.bias = nn.Parameter(bias.clone())
        self.conv_args, self.relu = conv_args, relu          # conv_args None => Linear
        self.w_bits, self.per_channel, self.frozen = w_bits, per_channel, False
        self.w_quant = True
        self.aq = ActQuant(a_bits, pct) if a_bits else None
        self.wshape = tuple(weight.shape)

    def _weight(self):
        if self.frozen:
            q = unpack_bits(self.packed, self.w_bits, self.numel).reshape(self.wshape)
            return dequantize_weight(q, self.wscale, self.wzp, self.wshape)
        return fake_quant_weight(self.weight, self.w_bits, self.per_channel) if self.w_quant \
            else self.weight

    def forward(self, x):
        w = self._weight()
        if self.conv_args is None:
            y = F.linear(x, w, self.bias)
        else:
            y = F.conv2d(x, w, self.bias, **self.conv_args)
        if self.relu:
            y = torch.clamp(y, 0, 6)
        return self.aq(y) if self.aq is not None else y

    @torch.no_grad()
    def freeze(self):
        """Replace the float weight by real N-bit packed storage + per-channel qparams."""
        scale, zp = weight_qparams(self.weight, self.w_bits, self.per_channel)
        q = quantize_weight(self.weight, scale, zp, self.w_bits)
        self.numel = q.numel()
        self.register_buffer("packed", pack_bits(q, self.w_bits))   # uint8
        self.register_buffer("wscale", scale)                       # fp16
        self.register_buffer("wzp", zp)                             # uint8
        b = self.bias.detach().clone()
        del self.weight, self.bias
        self.register_buffer("bias", b)                             # fp32
        self.frozen = True


class QInvertedResidual(InvertedResidual):
    """InvertedResidual whose residual-add output is also activation-quantised."""

    def forward(self, x):
        y = self.conv(x)
        if self.use_res:
            y = self.res_aq(x + y)
        return y


def _fold(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    std = torch.sqrt(bn.running_var + bn.eps)
    g = (bn.weight / std)
    w = conv.weight.detach() * g.reshape(-1, 1, 1, 1)
    b = bn.bias.detach() - bn.running_mean * g
    return w, b


def convert(model, w_bits=8, a_bits=8, first_last_bits=8, per_channel=True, pct=100.0):
    """Return a quantised copy of `model` (BN folded). Original model is left untouched."""
    import copy
    m = copy.deepcopy(model).cpu().eval()
    first_done = [False]

    def rec(parent):
        for name, child in list(parent.named_children()):
            if isinstance(child, ConvBNReLU):
                conv, bn = child[0], child[1]
                w, b = _fold(conv, bn)
                bits = first_last_bits if not first_done[0] else w_bits
                first_done[0] = True
                args = dict(stride=conv.stride, padding=conv.padding, groups=conv.groups)
                setattr(parent, name, QLayer(w, b, args, len(child) == 3, bits,
                                             per_channel, a_bits, pct))
            elif isinstance(child, InvertedResidual):
                child.__class__ = QInvertedResidual
                child.res_aq = ActQuant(a_bits, pct) if (a_bits and child.use_res) else nn.Identity()
                rec(child)
            elif isinstance(child, nn.Linear):
                setattr(parent, name, QLayer(child.weight.detach(), child.bias.detach(), None,
                                             False, first_last_bits, per_channel, None, pct))
            else:
                rec(child)

    rec(m)
    return m


def act_modules(m):
    return [x for x in m.modules() if isinstance(x, ActQuant)]


def set_act_mode(m, mode, measure=False):
    for a in act_modules(m):
        a.mode, a.measure = mode, measure


@torch.no_grad()
def calibrate(m, loader, device, n_batches=8):
    m.eval()
    set_act_mode(m, "calib")
    for i, (x, _) in enumerate(loader):
        if i >= n_batches:
            break
        m(x.to(device))
    for a in act_modules(m):
        a.finish_calibration()
    set_act_mode(m, "quant")


def freeze(m):
    for x in m.modules():
        if isinstance(x, QLayer):
            x.freeze()


# --------------------------------------------------------------------------- size accounting
def tensor_bytes(t):
    return t.numel() * t.element_size()


def fp32_model_bytes(model):
    """In-memory bytes of the original model (all parameters and buffers, incl. BN stats)."""
    return sum(tensor_bytes(t) for t in list(model.parameters()) + list(model.buffers()))


def weight_size_report(qm):
    """Bytes of a frozen quantised model, split into payload vs. overheads."""
    rep = dict(packed_weights=0, scales_fp16=0, zero_points_u8=0, biases_fp32=0,
               act_qparams=0, layer_metadata=0)
    for x in qm.modules():
        if isinstance(x, QLayer):
            assert x.frozen, "call freeze() first"
            rep["packed_weights"] += tensor_bytes(x.packed)
            rep["scales_fp16"] += tensor_bytes(x.wscale)
            rep["zero_points_u8"] += tensor_bytes(x.wzp)
            rep["biases_fp32"] += tensor_bytes(x.bias)
            rep["layer_metadata"] += 16        # weight shape (4 x int32) + bit-width bookkeeping
        if isinstance(x, ActQuant):
            rep["act_qparams"] += tensor_bytes(x.lo) + tensor_bytes(x.scale)
    rep["total"] = sum(rep.values())
    return rep


def activation_report(qm):
    """Per-image (batch=1) activation memory, measured via real packing in forward hooks.
    Call after a forward pass in measure mode."""
    fp32 = sum(a.fp32_bytes for a in act_modules(qm))
    packed = sum(a.packed_bytes for a in act_modules(qm))
    peak_fp32 = max(a.fp32_bytes for a in act_modules(qm))
    peak_packed = max(a.packed_bytes for a in act_modules(qm))
    return dict(fp32_total=fp32, packed_total=packed, fp32_peak=peak_fp32, packed_peak=peak_packed)
