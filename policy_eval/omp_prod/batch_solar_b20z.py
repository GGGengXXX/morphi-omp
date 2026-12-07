"""Multi-clip SolarRenderer 4-step batch worker for B20Z.

Loads the encoder pipelines ONCE for all assigned clips, then loads the 33B H3 transformer +
4-step & control LoRAs ONCE and samples every assigned clip at 4 steps with _native_cudnn.
Deletes each temporary member_*.safetensors right after decoding its solar_*.mp4 to keep disk usage tiny.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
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
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--first", type=Path, required=True)
    p.add_argument("--prompt", type=Path, required=True)
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--attention-backend", default="_native_cudnn")
    p.add_argument("--seed-base", type=int, default=100)
    p.add_argument("--forwards", type=int, default=4)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--keep-members", action="store_true")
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
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for idx, name in enumerate(args.cases):
        out_mp4 = args.out_dir / f"solar_{name}.mp4"
        if args.skip_existing and out_mp4.exists() and out_mp4.stat().st_size > 100_000:
            print(f"[{args.device}] SKIP {name} (already rendered)", flush=True)
            continue
        struct = args.input_dir / f"structure_{name}.mp4"
        assert struct.exists(), f"Missing {struct}"
        todo.append((idx, name, struct, args.cache_dir / f"member_{name}.safetensors", out_mp4))

    if not todo:
        print(f"[{args.device}] Nothing to render.", flush=True)
        return

    print(f"[{args.device}] Starting batch of {len(todo)} clips: {[x[1] for x in todo]}", flush=True)
    t_all = time.perf_counter()

    # Phase 1: Load Qwen3-VL + VAE encoders ONCE, encode all clips
    need_encode = [item for item in todo if not item[3].exists()]
    if need_encode:
        t_enc_load = time.perf_counter()
        os.environ["H3_REF_ROOT"] = str(h3_root)
        import omni_preencode as pre

        pre.ROOT = os.environ["H3_REF_ROOT"]
        pipes = pre.build_pipelines(args.device)
        prompt_text = args.prompt.read_text()
        first_abs = str(args.first.resolve())
        print(f"[{args.device}] Encoder pipelines loaded in {time.perf_counter()-t_enc_load:.1f}s", flush=True)

        for _, name, struct, member, _ in need_encode:
            t0 = time.perf_counter()
            obs = [
                {"media": str(struct.resolve()), "frames": "all"},
                {"media": first_abs, "frames": None},
            ]
            sample = {
                "id": f"solar_{name}",
                "target": str(struct.resolve()),
                "text": prompt_text,
                "observations": obs,
            }
            tensors, meta = pre.encode(sample, pipes, FRAMES)
            tmp_member = member.with_suffix(".safetensors.tmp")
            save_file(tensors, str(tmp_member), metadata={"omni": json.dumps(meta)})
            os.replace(tmp_member, member)
            del tensors
            print(
                f"[{args.device}] Encoded {name} in {time.perf_counter()-t0:.1f}s "
                f"({member.stat().st_size/1e6:.1f} MB)",
                flush=True,
            )

        del pipes
        gc.collect()
        torch.cuda.empty_cache()

    # Phase 2: Load 33B Ref2VA transformer + merge 4-step LoRA + inject control LoRA ONCE
    t_load = time.perf_counter()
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
    print(f"[{args.device}] 33B transformer + LoRAs ready ({merged} merged) in {time.perf_counter()-t_load:.1f}s", flush=True)

    for idx, name, _, member, out_mp4 in todo:
        seed = args.seed_base + idx
        t_s = time.perf_counter()
        batch = stream.read({"id": f"solar_{name}", "member": str(member)})
        with torch.no_grad():
            latents = core.generate(batch, noise_seed=seed, num_inference_steps=args.forwards + 1, renoise=True)
        t_sample = time.perf_counter() - t_s

        t_d = time.perf_counter()
        decoded = decode_h3_latents(conditioners.video_vae, latents, device=dev)
        tmp_mp4 = out_mp4.with_suffix(".mp4.tmp")
        tmp_mp4.write_bytes(_mp4_bytes(decoded))
        os.replace(tmp_mp4, out_mp4)
        t_dec = time.perf_counter() - t_d

        del batch, latents, decoded
        torch.cuda.empty_cache()

        if not args.keep_members and member.exists():
            member.unlink()

        meta = {
            "case": name,
            "device": args.device,
            "seed": seed,
            "forwards": args.forwards,
            "sample_s": round(t_sample, 2),
            "decode_s": round(t_dec, 2),
            "size_mb": round(out_mp4.stat().st_size / 1e6, 2),
        }
        (args.out_dir / f"meta_{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(
            f"[{args.device}] DONE {name} (seed={seed}): sample={t_sample:.1f}s decode={t_dec:.1f}s "
            f"size={meta['size_mb']:.2f} MB",
            flush=True,
        )

    print(f"[{args.device}] ALL {len(todo)} CLIPS FINISHED in {(time.perf_counter()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
