"""Causal SwiGLU-TCN architecture and binary PYKO v1 quantization/serialization."""

import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pyoko.audio import FEATURES

TCN_CHANNELS = 192
TCN_BLOCKS = 5
TCN_KERNEL = 3
TCN_DILATIONS = (1, 2, 4, 8, 16)
OUTPUTS = 9
LOOKAHEAD = 3
MODEL_FORMAT_VERSION = 1
WEIGHT_GROUP_SIZE = 32
PYKO_HEADER_FORMAT = "<4s2B6H"
PYKO_HEADER_SIZE = struct.calcsize(PYKO_HEADER_FORMAT)


def fake_quantize_group(
    weight: torch.Tensor,
    group_size: int = WEIGHT_GROUP_SIZE,
    export_perm=None,
    inverse_perm=None,
) -> torch.Tensor:
    """Apply STE symmetric group int8 fake quantization matching pack_pyk."""
    arranged = export_perm(weight) if export_perm is not None else weight
    group = min(group_size, arranged.shape[-1])
    blk = arranged.float().reshape(-1, group)
    amax = blk.detach().abs().amax(dim=1, keepdim=True)
    scale = (amax / 127.0).clamp_min(1e-6).half().float()
    q = (blk.detach() / scale).round().clamp(-127.0, 127.0)
    deq = (q * scale).reshape(arranged.shape)
    if inverse_perm is not None:
        deq = inverse_perm(deq)
    deq = deq.to(weight.dtype)
    return weight + (deq - weight).detach()


class TcnBlock(nn.Module):
    def __init__(self, channels=TCN_CHANNELS, kernel=TCN_KERNEL, dilation=1, dropout=0.12):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(channels, 2 * channels, kernel, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, qat: bool = False):
        w = (
            fake_quantize_group(
                self.conv.weight,
                export_perm=lambda t: t.permute(2, 1, 0).contiguous(),
                inverse_perm=lambda t: t.permute(2, 1, 0),
            )
            if qat
            else self.conv.weight
        )
        out = nn.functional.conv1d(
            nn.functional.pad(x, (self.pad, 0)),
            w,
            self.conv.bias,
            dilation=self.conv.dilation,
        )
        u, v = out.chunk(2, dim=1)
        return x + self.drop(u * nn.functional.silu(v))


class CausalTcn(nn.Module):
    """70-D spectral/cepstral+delta causal dilated SwiGLU-TCN with LayerNorm matching Rust PYKO."""

    def __init__(
        self,
        in_features=FEATURES,
        channels=TCN_CHANNELS,
        kernel=TCN_KERNEL,
        outputs=OUTPUTS,
        dropout=0.12,
    ):
        super().__init__()
        self.proj = nn.Linear(in_features, channels)
        self.blocks = nn.ModuleList(
            [TcnBlock(channels, kernel, dilation=d, dropout=dropout) for d in TCN_DILATIONS]
        )
        self.ln = nn.LayerNorm(channels)
        self.head = nn.Linear(channels, outputs)
        self.qat = False

    def forward(self, x):
        pw = (
            fake_quantize_group(
                self.proj.weight,
                export_perm=lambda t: t.t().contiguous(),
                inverse_perm=lambda t: t.t(),
            )
            if self.qat
            else self.proj.weight
        )
        h = nn.functional.silu(nn.functional.linear(x, pw, self.proj.bias)).transpose(1, 2)
        for block in self.blocks:
            h = block(h, qat=self.qat)
        hw = (
            fake_quantize_group(
                self.head.weight,
                export_perm=lambda t: t.t().contiguous(),
                inverse_perm=lambda t: t.t(),
            )
            if self.qat
            else self.head.weight
        )
        return nn.functional.linear(self.ln(h.transpose(1, 2)), hw, self.head.bias)


def quantize_group_matrix(arr: np.ndarray, group_size: int = WEIGHT_GROUP_SIZE):
    """Quantize a channel-last weight array per row-chunk to symmetric int8 + f16 scale."""
    group = min(group_size, arr.shape[-1])
    blk = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, group)
    amax = np.abs(blk).max(axis=1, keepdims=True)
    scale_f16 = np.maximum(amax / 127.0, 1e-6).astype("<f2")
    scale_f32 = scale_f16.astype(np.float32)
    q = np.clip(np.round(blk / scale_f32), -127, 127).astype(np.int8)
    deq = (q.astype(np.float32) * scale_f32).reshape(arr.shape)
    return scale_f16.tobytes() + q.tobytes(), deq


def _pack_f32_vec(tensor: torch.Tensor) -> bytes:
    return np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype="<f4").tobytes()


def _unpack_group_matrix(raw: bytes, cursor: int, shape: tuple[int, ...]):
    cols = shape[-1]
    group = min(WEIGHT_GROUP_SIZE, cols)
    total = int(np.prod(shape))
    groups = total // group
    scales_end = cursor + groups * 2
    quants_end = scales_end + total
    scales = (
        np.frombuffer(raw[cursor:scales_end], dtype="<f2").astype(np.float32).reshape(groups, 1)
    )
    quants = (
        np.frombuffer(raw[scales_end:quants_end], dtype=np.int8)
        .astype(np.float32)
        .reshape(groups, group)
    )
    return (quants * scales).reshape(shape), quants_end


def pack_pyk(net: CausalTcn) -> bytes:
    """Serialize CausalTcn to PYKO (versioned header + group-32 int8 matrices + f32 vectors)."""
    cpu_net = net.cpu()
    header = struct.pack(
        PYKO_HEADER_FORMAT,
        b"PYKO",
        MODEL_FORMAT_VERSION,
        WEIGHT_GROUP_SIZE,
        FEATURES,
        TCN_CHANNELS,
        TCN_BLOCKS,
        TCN_KERNEL,
        OUTPUTS,
        LOOKAHEAD,
    )
    chunks = [header]
    with torch.no_grad():

        def pack_mat(param, to_export, from_export):
            blob, deq = quantize_group_matrix(to_export(param.detach()).numpy())
            chunks.append(blob)
            param.copy_(from_export(torch.from_numpy(deq)))

        pack_mat(cpu_net.proj.weight, lambda t: t.t().contiguous(), lambda t: t.t())
        chunks.append(_pack_f32_vec(cpu_net.proj.bias))
        for block in cpu_net.blocks:
            pack_mat(
                block.conv.weight,
                lambda t: t.permute(2, 1, 0).contiguous(),
                lambda t: t.permute(2, 1, 0),
            )
            chunks.append(_pack_f32_vec(block.conv.bias))
        chunks.append(_pack_f32_vec(cpu_net.ln.weight))
        chunks.append(_pack_f32_vec(cpu_net.ln.bias))
        pack_mat(cpu_net.head.weight, lambda t: t.t().contiguous(), lambda t: t.t())
        chunks.append(_pack_f32_vec(cpu_net.head.bias))
    return b"".join(chunks)


def load_pyk(path: str | Path, device="cpu") -> CausalTcn:
    """Load a PYKO weight file back into CausalTcn for validation or export checks."""
    raw = Path(path).read_bytes()
    if len(raw) < PYKO_HEADER_SIZE:
        raise ValueError(f"truncated PYKO file ({len(raw)} bytes)")
    magic, version, group_size, feats, ch, blocks, k, out_d, la = struct.unpack(
        PYKO_HEADER_FORMAT, raw[:PYKO_HEADER_SIZE]
    )
    expected = (
        MODEL_FORMAT_VERSION,
        WEIGHT_GROUP_SIZE,
        FEATURES,
        TCN_CHANNELS,
        TCN_BLOCKS,
        TCN_KERNEL,
        OUTPUTS,
        LOOKAHEAD,
    )
    if magic != b"PYKO" or (version, group_size, feats, ch, blocks, k, out_d, la) != expected:
        raise ValueError(
            f"unexpected PYKO header {(magic, version, group_size, feats, ch, blocks, k, out_d, la)}"
        )
    net = CausalTcn().eval()
    cursor = PYKO_HEADER_SIZE
    with torch.no_grad():
        w, cursor = _unpack_group_matrix(raw, cursor, (feats, ch))
        net.proj.weight.copy_(torch.from_numpy(w.T))
        net.proj.bias.copy_(
            torch.from_numpy(np.frombuffer(raw[cursor : cursor + ch * 4], dtype="<f4").copy())
        )
        cursor += ch * 4
        for block in net.blocks:
            bw, cursor = _unpack_group_matrix(raw, cursor, (k, ch, 2 * ch))
            block.conv.weight.copy_(torch.from_numpy(bw).permute(2, 1, 0))
            block.conv.bias.copy_(
                torch.from_numpy(
                    np.frombuffer(raw[cursor : cursor + 2 * ch * 4], dtype="<f4").copy()
                )
            )
            cursor += 2 * ch * 4
        net.ln.weight.copy_(
            torch.from_numpy(np.frombuffer(raw[cursor : cursor + ch * 4], dtype="<f4").copy())
        )
        cursor += ch * 4
        net.ln.bias.copy_(
            torch.from_numpy(np.frombuffer(raw[cursor : cursor + ch * 4], dtype="<f4").copy())
        )
        cursor += ch * 4
        hw, cursor = _unpack_group_matrix(raw, cursor, (ch, out_d))
        net.head.weight.copy_(torch.from_numpy(hw.T))
        net.head.bias.copy_(
            torch.from_numpy(np.frombuffer(raw[cursor : cursor + out_d * 4], dtype="<f4").copy())
        )
        cursor += out_d * 4
    if cursor != len(raw):
        raise ValueError(f"trailing PYKO bytes: {len(raw) - cursor}")
    return net.to(device)
