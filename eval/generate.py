#!/usr/bin/env python3
"""Generate VBench videos with RECAP, or with dense attention as the reference.

    python eval/generate.py --model-path /path/to/cogvideox1.5-5b \
        --config configs/cogvideox1.5_normal_fast.json --dense --out runs/cog_dense
    python eval/generate.py --model-path /path/to/cogvideox1.5-5b \
        --config configs/cogvideox1.5_normal_fast.json --out runs/cog_normal_fast

Prompt i is line i of the model's VBench prompt file. It writes <out>/<i>/frames/*.png,
video.mp4 and record.json. Finished prompts are skipped, so a run can be restarted.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recap import install, load_config  # noqa: E402

PROMPT_DIR = ROOT / "eval" / "prompts"

WAN_NEGATIVE = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG "
    "compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly "
    "drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, "
    "messy background, three legs, many people in the background, walking backwards"
)
HUNYUAN_NEGATIVE = (
    "Aerial view, aerial view, overexposed, low quality, deformation, a poor "
    "composition, bad hands, bad teeth, bad eyes, bad limbs, distortion"
)

# The settings of scripts/*_t2v_inference.py.
MODELS = {
    "cogvideox1.5": dict(prompts="all_dimension_longer.txt", height=768, width=1360,
                         num_frames=81, guidance_scale=6.0, fps=8, negative_prompt=None),
    "wan2.1-1.3b": dict(prompts="all_dimension_longer.txt", height=480, width=832,
                        num_frames=81, guidance_scale=5.0, fps=16, flow_shift=3.0,
                        negative_prompt=WAN_NEGATIVE),
    "hunyuan": dict(prompts="hunyuan_all_dimension.txt", height=720, width=1280,
                    num_frames=129, guidance_scale=6.0, fps=24, flow_shift=7.0,
                    negative_prompt=HUNYUAN_NEGATIVE),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--config", required=True,
                        help="RECAP config JSON (with --dense, only its model is used)")
    parser.add_argument("--out", required=True, help="run directory")
    parser.add_argument("--dense", action="store_true", help="run the unmodified model")
    parser.add_argument("--prompts", default=None,
                        help="prompt file (default: the model's file in eval/prompts/)")
    parser.add_argument("--indices", default=None,
                        help="prompt indices, e.g. 0-99,200 (default: all)")
    parser.add_argument("--shard", default="0/1",
                        help="k/n: take every n-th selected prompt starting at k")
    parser.add_argument("--seed", type=int, default=0, help="seed of every prompt")
    parser.add_argument("--no-offload", action="store_true")
    return parser.parse_args()


def load_prompts(path: Path) -> list[str]:
    if not path.is_file():
        raise SystemExit(f"{path} not found; run `bash eval/download_prompts.sh` first")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]


def parse_indices(spec: str | None, count: int) -> list[int]:
    if not spec:
        return list(range(count))
    indices = set()
    try:
        for part in spec.split(","):
            lo, _, hi = part.strip().partition("-")
            indices.update(range(int(lo), int(hi or lo) + 1))
    except ValueError:
        raise SystemExit(f"bad --indices {spec!r}, expected e.g. 0-99,200") from None
    if not indices or max(indices) >= count:
        raise SystemExit(f"--indices must lie in 0-{count - 1}")
    return sorted(indices)


def take_shard(indices: list[int], spec: str) -> list[int]:
    k, _, n = spec.partition("/")
    k, n = int(k), int(n)
    if not 0 <= k < n:
        raise SystemExit("--shard must be k/n with 0 <= k < n")
    return indices[k::n]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_pipeline(model: str, model_path: str, offload: bool):
    settings = MODELS[model]
    if model == "cogvideox1.5":
        from diffusers import CogVideoXPipeline

        pipe = CogVideoXPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    elif model == "wan2.1-1.3b":
        from diffusers import AutoencoderKLWan, WanPipeline
        from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

        vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae",
                                               torch_dtype=torch.float32)
        pipe = WanPipeline.from_pretrained(model_path, vae=vae, torch_dtype=torch.bfloat16)
        pipe.scheduler = UniPCMultistepScheduler(
            prediction_type="flow_prediction", use_flow_sigmas=True,
            num_train_timesteps=1000, flow_shift=settings["flow_shift"],
        )
    else:
        from diffusers import (FlowMatchEulerDiscreteScheduler, HunyuanVideoPipeline,
                               HunyuanVideoTransformer3DModel)

        transformer = HunyuanVideoTransformer3DModel.from_pretrained(
            model_path, subfolder="transformer", torch_dtype=torch.bfloat16
        )
        pipe = HunyuanVideoPipeline.from_pretrained(
            model_path, transformer=transformer,
            scheduler=FlowMatchEulerDiscreteScheduler(shift=settings["flow_shift"]),
            torch_dtype=torch.bfloat16,
        )
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    if model == "cogvideox1.5":
        pipe.vae.enable_slicing()
    if model in ("cogvideox1.5", "hunyuan"):
        pipe.vae.enable_tiling()
    return pipe


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    model = config.model
    settings = MODELS[model]
    prompts = load_prompts(Path(args.prompts) if args.prompts
                           else PROMPT_DIR / settings["prompts"])
    indices = take_shard(parse_indices(args.indices, len(prompts)), args.shard)
    out = Path(args.out)
    todo = [i for i in indices if not (out / f"{i:03d}" / "record.json").is_file()]
    print(f"{f'{model} dense' if args.dense else Path(args.config).stem}: "
          f"{len(indices) - len(todo)} done, {len(todo)} to generate -> {out}")
    if not todo:
        return

    from diffusers.utils import export_to_video

    pipe = load_pipeline(model, args.model_path, not args.no_offload)
    session = None if args.dense else install(pipe, config)
    for index in todo:
        prompt = prompts[index]
        sample = out / f"{index:03d}"
        shutil.rmtree(sample, ignore_errors=True)
        (sample / "frames").mkdir(parents=True)
        if session is not None:
            session.reset()
            if model == "hunyuan":
                from recap.models import hunyuan

                hunyuan.retarget_text_tokens(session.operator.layout,
                                             hunyuan.prompt_text_tokens(pipe, prompt))

        seed_everything(args.seed)
        call = dict(
            prompt=prompt, height=settings["height"], width=settings["width"],
            num_frames=settings["num_frames"],
            num_inference_steps=config.schedule.num_steps,
            guidance_scale=settings["guidance_scale"],
            generator=torch.Generator(device="cuda").manual_seed(args.seed),
            output_type="pil",
        )
        if settings["negative_prompt"]:
            call["negative_prompt"] = settings["negative_prompt"]
        torch.cuda.synchronize()
        started = time.perf_counter()
        frames = pipe(**call).frames[0]
        torch.cuda.synchronize()
        latency = time.perf_counter() - started

        for i, frame in enumerate(frames):
            frame.save(sample / "frames" / f"frame_{i:04d}.png")
        export_to_video(frames, str(sample / "video.mp4"), fps=settings["fps"])
        record = dict(index=index, prompt=prompt, seed=args.seed, latency_sec=latency)
        (sample / "record.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"[{index:03d}] {latency:.1f} s")


if __name__ == "__main__":
    main()
