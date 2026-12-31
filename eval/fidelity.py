#!/usr/bin/env python3
"""Fidelity of a run to its dense reference: PSNR, SSIM and LPIPS with pyiqa 0.1.12.

    python eval/fidelity.py --dense runs/cog_dense --method runs/cog_normal_fast

Paired lossless PNG frames are scored one frame at a time and averaged over the frames of
each video, then over videos. Prompts finished in both runs are scored, and the result
is saved to <method>/fidelity.json.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image

PYIQA_VERSION = "0.1.12"
METRICS = {
    "psnr": {"type": "PSNR", "test_y_channel": False},
    "ssim": {"type": "SSIM", "downsample": False, "test_y_channel": True},
    "lpips": {"type": "LPIPS", "net": "alex", "version": "0.1"},
}


def load_pyiqa():
    # pyiqa 0.1.12 imports imgaug, which reads NumPy aliases removed in NumPy 2.
    if not hasattr(np, "sctypes"):
        np.sctypes = {
            "int": [np.int8, np.int16, np.int32, np.int64],
            "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
            "float": [np.float16, np.float32, np.float64],
            "complex": [np.complex64, np.complex128],
            "others": [bool, object, bytes, str, np.void],
        }
    for name, alias in (("bool", bool), ("int", int), ("float", float),
                        ("complex", complex), ("object", object), ("str", str)):
        if not hasattr(np, name):
            setattr(np, name, alias)

    import pyiqa
    from pyiqa.default_model_configs import DEFAULT_CONFIGS

    version = importlib.metadata.version("pyiqa")
    if version != PYIQA_VERSION:
        raise SystemExit(f"pyiqa {PYIQA_VERSION} is required, found {version}")
    defaults = {name: DEFAULT_CONFIGS[name]["metric_opts"] for name in METRICS}
    if defaults != METRICS:
        raise SystemExit(f"unexpected pyiqa metric settings: {defaults}")
    return pyiqa


def finished(run: Path) -> dict[int, dict]:
    return {int(path.parent.name): json.loads(path.read_text())
            for path in run.glob("*/record.json") if path.parent.name.isdigit()}


def load_frame(path: Path) -> torch.Tensor:
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.stack([image])).permute(0, 3, 1, 2)


def score_video(metrics: dict, dense: Path, method: Path, device: str) -> dict[str, float]:
    ref_paths = sorted((dense / "frames").glob("frame_*.png"))
    cmp_paths = sorted((method / "frames").glob("frame_*.png"))
    if not ref_paths or len(ref_paths) != len(cmp_paths):
        raise SystemExit(f"frame count mismatch: {dense} has {len(ref_paths)}, "
                         f"{method} has {len(cmp_paths)}")
    values = {name: [] for name in metrics}
    with torch.inference_mode():
        for ref_path, cmp_path in zip(ref_paths, cmp_paths):
            ref, cmp = load_frame(ref_path), load_frame(cmp_path)
            if ref.shape != cmp.shape:
                raise SystemExit(f"frame size mismatch: {ref_path} vs {cmp_path}")
            ref, cmp = ref.to(device), cmp.to(device)
            for name, metric in metrics.items():
                values[name].append(float(metric(cmp, ref).item()))
    return {name: mean(scores) for name, scores in values.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dense", required=True, help="dense run directory")
    parser.add_argument("--method", required=True, help="RECAP run directory")
    parser.add_argument("--out", default=None, help="default: <method>/fidelity.json")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    dense, method = Path(args.dense), Path(args.method)
    out = Path(args.out) if args.out else method / "fidelity.json"
    dense_records, method_records = finished(dense), finished(method)
    indices = sorted(dense_records.keys() & method_records.keys())
    if not indices:
        raise SystemExit("no prompt is finished in both runs")

    rows = {}
    if out.is_file():  # resume: keep videos already scored against the same runs
        old = json.loads(out.read_text())
        if (old.get("dense"), old.get("method")) == (str(dense), str(method)):
            rows = {row["index"]: row for row in old["per_video"]}

    device = args.device if torch.cuda.is_available() else "cpu"
    pyiqa = load_pyiqa()
    metrics = {name: pyiqa.create_metric(name, device=device) for name in METRICS}
    result = {}
    for index in indices:
        if index not in rows:
            scores = score_video(metrics, dense / f"{index:03d}", method / f"{index:03d}",
                                 device)
            rows[index] = {"index": index, **scores}
            print(f"[{index:03d}] PSNR {scores['psnr']:.2f}  SSIM {scores['ssim']:.4f}  "
                  f"LPIPS {scores['lpips']:.4f}")
        per_video = [rows[i] for i in indices if i in rows]
        scored = [row["index"] for row in per_video]
        speedup = (mean(dense_records[i]["latency_sec"] for i in scored)
                   / mean(method_records[i]["latency_sec"] for i in scored))
        result = {
            "dense": str(dense), "method": str(method), "num_videos": len(per_video),
            **{name: mean(row[name] for row in per_video) for name in METRICS},
            "speedup": speedup, "per_video": per_video,
        }
        out.write_text(json.dumps(result, indent=2) + "\n")

    print(f"{result['num_videos']} videos: PSNR {result['psnr']:.2f}  "
          f"SSIM {result['ssim']:.4f}  LPIPS {result['lpips']:.4f}  "
          f"speedup {result['speedup']:.2f}x  -> {out}")


if __name__ == "__main__":
    main()
