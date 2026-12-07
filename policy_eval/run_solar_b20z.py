"""Run SolarRenderer 4-step on B20Z with free real-photo appearance reference (frames=None)."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

SOLAR_ROOT = Path("/workspace/cdz/SolarRenderer")
sys.path.insert(0, str(SOLAR_ROOT / "src"))
sys.path.insert(0, str(SOLAR_ROOT / "tools"))

FRAMES = 158
RANK = ALPHA = 384
SILENCE = SOLAR_ROOT / "assets" / "h3_silence_153_158_170.safetensors"


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--h3", default="/workspace/cdz/models/solarrenderer_4step_4c774a9/h3")
    p.add_argument("--control", default="/workspace/cdz/models/solarrenderer_4step_4c774a9/weights/solarrenderer_control_lora.safetensors")
    p.add_argument("--fewstep", default="/workspace/cdz/models/solarrenderer_4step_4c774a9/weights/solarrenderer_4step_lora.safetensors")
    p.add_argument("--structure", required=True)
    p.add_argument("--first", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bind-first", action="store_true", help="If set, binds --first to frame [0]; default uses free appearance reference (frames=None)")
    p.add_argument("--cache-member", default="", help="Optional persistent path for encoded member.safetensors")
    p.add_argument("--attention-backend", default="_native_cudnn")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--forwards", type=int, default=4)
    p.add_argument("--device", default="cuda:2")
    return p.parse_args()


def lora_pairs(path: str):
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(path, framework="pt") as handle:
        meta = handle.metadata() or {}
    return load_file(path), float(meta.get("alpha", ALPHA))


def main():
    args = parse()
    import torch
    from safetensors.torch import save_file

    h3_root = Path(args.h3).resolve()
    tf_sub = "transformer_ref" if (h3_root / "transformer_ref").exists() else "transformer"
    print(f"[SolarB20Z] h3={h3_root} (subfolder={tf_sub}), device={args.device}, bind_first={args.bind_first}", flush=True)

    with tempfile.TemporaryDirectory() as work:
        # Phase 1: Encode structure + real appearance reference + 6-part prompt (or reuse cache)
        t0 = time.perf_counter()
        member = args.cache_member or f"{work}/member.safetensors"
        if not (args.cache_member and Path(member).exists()):
            os.environ["H3_REF_ROOT"] = str(h3_root)
            import omni_preencode as pre

            pre.ROOT = os.environ["H3_REF_ROOT"]
            pipes = pre.build_pipelines(args.device)
            prompt_text = Path(args.prompt).read_text()
            obs = [
                {"media": str(Path(args.structure).resolve()), "frames": "all"},
                {"media": str(Path(args.first).resolve()), "frames": [0] if args.bind_first else None},
            ]
            sample = {
                "id": Path(args.out).stem,
                "target": str(Path(args.structure).resolve()),
                "text": prompt_text,
                "observations": obs,
            }
            tensors, meta = pre.encode(sample, pipes, FRAMES)
            Path(member).parent.mkdir(parents=True, exist_ok=True)
            save_file(tensors, member, metadata={"omni": json.dumps(meta)})
            del pipes, tensors
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[SolarB20Z] Encoded in {time.perf_counter() - t0:.1f}s (canvas={meta.get('canvas')})", flush=True)
        else:
            print(f"[SolarB20Z] Reusing cached {member}", flush=True)

        # Phase 2: Load 33B Ref2VA transformer + merge 4-step LoRA + inject control LoRA -> 4-step sample
        t1 = time.perf_counter()
        from solarwm.backends.minimax_h3.artifacts import load_silence_latents
        from solarwm.backends.minimax_h3.inference import _mp4_bytes, decode_h3_latents
        from solarwm.backends.minimax_h3.lora import inject_h3_lora, merge_lora_delta
        from solarwm.backends.minimax_h3.observations import observation_profile_from_train_config
        from solarwm.backends.minimax_h3.omni_data import H3OmniStream
        from solarwm.backends.minimax_h3.optional import load_conditioners, load_transformer
        from solarwm.backends.minimax_h3.stage0p5 import H3Stage0p5Core

        dev = torch.device(args.device)
        torch.cuda.set_device(dev)
        model_cfg = {
            "checkpoint_path": str(h3_root),
            "transformer_subfolder": tf_sub,
            "torch_dtype": "bfloat16",
            "attention_backend": args.attention_backend,
            "adapter": {"rank": RANK, "alpha": ALPHA, "dropout": 0.0},
        }
        modules = load_transformer(model_cfg, device=dev)
        pairs, alpha = lora_pairs(args.fewstep)
        rank = int(next(v for k, v in pairs.items() if k.endswith("lora_A.weight")).shape[0])
        merged = merge_lora_delta(modules.transformer, pairs, alpha=alpha, rank=rank, scale=1.0)
        print(f"[SolarB20Z] Merged 4-step LoRA into {merged} weights in {time.perf_counter() - t1:.1f}s", flush=True)

        wrapped, lora = inject_h3_lora(modules.transformer, model_cfg["adapter"], base_identity={})
        cpairs, _ = lora_pairs(args.control)
        lora.load_state_dict({f"base_model.model.{k}": v for k, v in cpairs.items()}, broadcast=False)
        conditioners = load_conditioners(
            model_cfg, device=dev, qwen=False, video_vae=True, audio_vae=False, schedulers=False
        )
        silence, _ = load_silence_latents(str(SILENCE), pixel_frames=FRAMES)
        core = H3Stage0p5Core(
            wrapped, silence, dev, geometry=None,
            observations=observation_profile_from_train_config({}), flow_map=False,
        )

        stream = object.__new__(H3OmniStream)
        stream.root, stream.current_plan_fingerprint, stream.aligned_control = "/", "render", False
        batch = stream.read({"id": Path(args.out).stem, "member": member})

        t2 = time.perf_counter()
        with torch.no_grad():
            latents = core.generate(batch, noise_seed=args.seed, num_inference_steps=args.forwards + 1, renoise=True)
        print(f"[SolarB20Z] Sampled {args.forwards} steps in {time.perf_counter() - t2:.1f}s", flush=True)

        t3 = time.perf_counter()
        decoded = decode_h3_latents(conditioners.video_vae, latents, device=dev)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.with_suffix(".mp4.tmp").write_bytes(_mp4_bytes(decoded))
        os.replace(out_path.with_suffix(".mp4.tmp"), out_path)
        print(f"[SolarB20Z] Decoded & saved {out_path} in {time.perf_counter() - t3:.1f}s (total {time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
