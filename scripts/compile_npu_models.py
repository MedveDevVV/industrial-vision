#!/usr/bin/env python3
import os
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules.block import Attention, C2f, C2PSA

MODELS = [
    ("models/person/yolo11n.pt", "models/person/yolo11n.bm"),
    ("models/ppe/ppe_yolo11n_best.pt", "models/ppe/ppe_yolo11n_best.bm"),
    ("models/smoke_fire/best.pt", "models/smoke_fire/best.bm"),
]
IMGSZ = 640


def _split_conv(conv_mod: nn.Module, c_half: int):
    old = conv_mod.conv

    def half(start: int, end: int) -> nn.Module:
        m = deepcopy(conv_mod)
        nc = nn.Conv2d(
            old.in_channels, c_half,
            kernel_size=old.kernel_size, stride=old.stride,
            padding=old.padding, dilation=old.dilation,
            groups=old.groups, bias=old.bias is not None,
        )
        nc.weight.data.copy_(old.weight.data[start:end])
        if old.bias is not None:
            nc.bias.data.copy_(old.bias.data[start:end])
        m.conv = nc

        obn = conv_mod.bn
        nbn = nn.BatchNorm2d(c_half)
        nbn.weight.data.copy_(obn.weight.data[start:end])
        nbn.bias.data.copy_(obn.bias.data[start:end])
        nbn.running_mean.data.copy_(obn.running_mean.data[start:end])
        nbn.running_var.data.copy_(obn.running_var.data[start:end])
        nbn.eps = obn.eps
        nbn.momentum = obn.momentum
        m.bn = nbn
        return m

    return half(0, c_half), half(c_half, 2 * c_half)


def patch_yolo11_for_npu(root: nn.Module) -> int:
    count = 0
    for m in root.modules():
        if isinstance(m, C2f):
            c = int(m.c)
            m.cv1a, m.cv1b = _split_conv(m.cv1, c)

            def fwd_c2f(self, x):
                y = [self.cv1a(x), self.cv1b(x)]
                y.extend(blk(y[-1]) for blk in self.m)
                return self.cv2(torch.cat(y, 1))

            m.forward = fwd_c2f.__get__(m, m.__class__)
            count += 1
        elif isinstance(m, C2PSA):
            c = int(m.c)
            m.cv1a, m.cv1b = _split_conv(m.cv1, c)

            def fwd_c2psa(self, x):
                a = self.cv1a(x)
                b = self.m(self.cv1b(x))
                return self.cv2(torch.cat((a, b), 1))

            m.forward = fwd_c2psa.__get__(m, m.__class__)
            count += 1
        elif isinstance(m, Attention):
            nh = int(m.num_heads)
            kd = int(m.key_dim)
            hd = int(m.head_dim)
            dim = nh * hd
            old_qkv = m.qkv.conv
            v_conv = deepcopy(m.qkv)
            nc = nn.Conv2d(old_qkv.in_channels, dim, kernel_size=1, stride=1, padding=0, bias=old_qkv.bias is not None)
            idx = []
            step = 2 * kd + hd
            for h_i in range(nh):
                idx.extend(range(h_i * step + 2 * kd, (h_i + 1) * step))
            nc.weight.data.copy_(old_qkv.weight.data[idx])
            if old_qkv.bias is not None:
                nc.bias.data.copy_(old_qkv.bias.data[idx])
            v_conv.conv = nc
            if hasattr(v_conv, "bn") and isinstance(v_conv.bn, nn.BatchNorm2d):
                obn = m.qkv.bn
                nbn = nn.BatchNorm2d(dim)
                nbn.weight.data.copy_(obn.weight.data[idx])
                nbn.bias.data.copy_(obn.bias.data[idx])
                nbn.running_mean.data.copy_(obn.running_mean.data[idx])
                nbn.running_var.data.copy_(obn.running_var.data[idx])
                nbn.eps = obn.eps
                nbn.momentum = obn.momentum
                v_conv.bn = nbn
            m.v_conv = v_conv

            def fwd_attn(self, x):
                v = self.v_conv(x)
                pool = torch.nn.functional.adaptive_avg_pool2d(v, 1)
                return self.proj(pool + self.pe(v))

            m.forward = fwd_attn.__get__(m, m.__class__)
            count += 1
    return count


def prepare_calibration_images(calib_dir: Path, max_images: int = 24):
    calib_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for video_path in sorted(Path(".").rglob("*")):
        if video_path.suffix.lower() not in {".mp4", ".webm", ".avi", ".mkv"}:
            continue
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 100
        step = max(1, total // 10)
        idx = 0
        while cap.isOpened() and saved < max_images:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                resized = cv2.resize(frame, (IMGSZ, IMGSZ))
                cv2.imwrite(str(calib_dir / f"calib_{saved:03d}.jpg"), resized)
                saved += 1
            idx += 1
        cap.release()
        if saved >= max_images:
            break

    while saved < 8:
        img = np.random.randint(0, 255, (IMGSZ, IMGSZ, 3), dtype=np.uint8)
        cv2.imwrite(str(calib_dir / f"calib_{saved:03d}.jpg"), img)
        saved += 1
    print(f"[CALIB] Подготовлено изображений: {saved} в {calib_dir}")


def export_raw_onnx(pt_path: Path, onnx_path: Path):
    yolo = YOLO(str(pt_path))
    model = yolo.model.eval().cpu()
    patched = patch_yolo11_for_npu(model)

    names = getattr(yolo, "names", None) or getattr(model, "names", {})
    if isinstance(names, dict):
        lines = [names[i] for i in range(len(names))]
    else:
        lines = list(names)
    cls_path = pt_path.with_suffix(".classes.txt")
    cls_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    detect = model.model[-1]
    nl = detect.nl
    detect.export = True
    detect.format = "onnx"
    detect.dynamic = False

    def forward_raw(self, x):
        return [torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1) for i in range(self.nl)]

    detect.forward = forward_raw.__get__(detect, detect.__class__)

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, im):
            y = self.m(im)
            if isinstance(y, (list, tuple)):
                if len(y) == 2 and isinstance(y[0], list):
                    return tuple(y[0])
                if len(y) >= 1 and isinstance(y[0], torch.Tensor) and y[0].dim() == 4:
                    return tuple(y[:nl])
                return tuple(y)
            return y

    dummy = torch.zeros(1, 3, IMGSZ, IMGSZ)
    torch.onnx.export(
        Wrap(model).eval(),
        dummy,
        str(onnx_path),
        opset_version=12,
        input_names=["images"],
        output_names=[f"output{i}" for i in range(nl)],
        dynamic_axes=None,
    )
    print(f"[ONNX] {pt_path} -> {onnx_path} (patched blocks: {patched}, classes: {len(lines)})")


def compile_with_hhb(onnx_path: Path, bm_path: Path, calib_dir: Path, work_dir: Path):
    if work_dir.exists():
        shutil.rmtree(work_dir)
    cmd = [
        "hhb", "-D",
        "--model-file", str(onnx_path),
        "--data-scale-div", "255",
        "--board", "th1520",
        "--input-name", "images",
        "--output-name", "output0;output1;output2",
        "--input-shape", f"1 3 {IMGSZ} {IMGSZ}",
        "--calibrate-dataset", str(calib_dir),
        "--quantization-scheme", "int8_asym",
        "--output-dir", str(work_dir),
    ]
    print("[HHB]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    generated_bm = work_dir / "shl.hhb.bm"
    if not generated_bm.exists():
        raise FileNotFoundError(f"HHB не создал {generated_bm}")
    shutil.copy2(generated_bm, bm_path)
    print(f"[OK] Скомпилировано для NPU: {bm_path} ({bm_path.stat().st_size // 1024} KB)")


def main():
    tmp_root = Path("/tmp/npu_build")
    calib_dir = tmp_root / "calib"
    prepare_calibration_images(calib_dir)

    for pt_str, bm_str in MODELS:
        pt_path = Path(pt_str)
        bm_path = Path(bm_str)
        onnx_tmp = tmp_root / f"{pt_path.stem}_raw.onnx"
        hhb_out = tmp_root / f"hhb_{pt_path.stem}"
        export_raw_onnx(pt_path, onnx_tmp)
        compile_with_hhb(onnx_tmp, bm_path, calib_dir, hhb_out)


if __name__ == "__main__":
    main()