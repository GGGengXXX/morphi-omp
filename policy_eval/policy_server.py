"""Local HTTP inference server for Morphic ground_trash pi0.5 policy (23D chunk-reference)."""
import argparse
import base64
import contextlib
import json
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import draccus
import numpy as np
import torch
import transformers.utils
if not hasattr(transformers.utils, "torch_compilable_check"):
    transformers.utils.torch_compilable_check = lambda *a, **kw: None
from accelerate import init_empty_weights
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, PaliGemmaWithExpertModel


def _compat_embed_image(self, image: torch.Tensor):
    out_dtype = image.dtype
    if image.dtype != torch.float32:
        image = image.to(torch.float32)
    out = self.paligemma.model.get_image_features(image)
    if hasattr(out, "pooler_output"):
        # transformers 5.x PaliGemmaModel.get_image_features no longer divides by sqrt(hidden_size)
        out = out.pooler_output
    else:
        out = out * (self.paligemma.config.text_config.hidden_size ** 0.5)
    return out.to(out_dtype) if out.dtype != out_dtype else out


PaliGemmaWithExpertModel.embed_image = _compat_embed_image

DEFAULT_CHECKPOINT = (
    "/mnt/data/cpfs/b5/outputs/ljx/wbc_ground_trash/"
    "1125_ground_trash_24source_pi05_mobile23_chunk_reference_trainmask_"
    "no_extra_eef_delta_mask_tail_reverse_filter_suffix_rotate/checkpoints/100000/pretrained_model"
)


@contextlib.contextmanager
def bounded_memory_construction():
    original = PaliGemmaWithExpertModel.__init__

    def initialize(model, *args, **kwargs):
        with init_empty_weights(include_buffers=False):
            original(model, *args, **kwargs)
        model._apply(lambda t: torch.empty_like(t, device="cpu") if t.is_meta else t)

    with patch.object(PaliGemmaWithExpertModel, "__init__", initialize):
        yield


class Pi05Engine:
    def __init__(self, checkpoint_path: str, device: str = "cuda", disable_crop: bool = True, seed: int = 42):
        t0 = time.time()
        self.device = device
        self.seed = seed
        ckpt = Path(checkpoint_path)
        raw_cfg = json.loads((ckpt / "config.json").read_text())
        if "metadata_conditioning" in raw_cfg:
            assert not raw_cfg["metadata_conditioning"].get("enabled", False), "Active metadata_conditioning!"
            raw_cfg.pop("metadata_conditioning")
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(raw_cfg, tf)
            clean_cfg_path = tf.name
        try:
            cfg = draccus.parse(PreTrainedConfig, clean_cfg_path, args=[])
        finally:
            Path(clean_cfg_path).unlink(missing_ok=True)
        cfg.compile_model = False
        cfg.gradient_checkpointing = False
        cfg.device = device
        if disable_crop:
            cfg.image_crop_enabled = False
            cfg.image_crop_augmentation_enabled = False
        with bounded_memory_construction():
            self.policy = PI05Policy.from_pretrained(str(ckpt), config=cfg)
        self.policy.config.compile_model = False
        self.policy.config.gradient_checkpointing = False
        if disable_crop:
            self.policy.config.image_crop_enabled = False
            self.policy.config.image_crop_augmentation_enabled = False
        self.policy = self.policy.to(device)
        self.policy.eval()
        # transformers 5.x GemmaTextScaledWordEmbedding scales by sqrt(2048) inside embed_tokens,
        # while PI05 embed_prefix multiplies by sqrt(2048) again; disable double scaling.
        et = self.policy.model.paligemma_with_expert.paligemma.model.language_model.embed_tokens
        if hasattr(et, "embed_scale"):
            et.embed_scale.fill_(1.0)
        if hasattr(self.policy.model, "gradient_checkpointing_disable"):
            self.policy.model.gradient_checkpointing_disable()

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=str(ckpt),
        )
        for step in getattr(self.preprocessor, "steps", []):
            if hasattr(step, "noise_std"):
                step.noise_std = 0.0
            if hasattr(step, "enabled") and "noise" in type(step).__name__.lower():
                step.enabled = False
        print(
            f"[Pi05Engine] Loaded {ckpt} on {device} in {time.time() - t0:.1f}s "
            f"(image_crop_enabled={self.policy.config.image_crop_enabled}, "
            f"n_action_steps={self.policy.config.n_action_steps})",
            flush=True,
        )

    @torch.inference_mode()
    def predict(self, images_rgb: dict[str, np.ndarray], state64: np.ndarray, task: str = "酒店捡垃圾"):
        t0 = time.time()
        batch = {}
        for cam in ("head", "left", "right"):
            img = np.asarray(images_rgb[cam], dtype=np.uint8)
            assert img.ndim == 3 and img.shape[2] == 3, f"Bad image shape for {cam}: {img.shape}"
            # (H, W, 3) uint8 -> (1, 3, H, W) float32 in [0, 1]
            ten = torch.from_numpy(img).permute(2, 0, 1).contiguous().float().div_(255.0).unsqueeze(0)
            batch[f"observation.images.{cam}"] = ten
        st = np.asarray(state64, dtype=np.float32).reshape(1, 64)
        batch["observation.state"] = torch.from_numpy(st)
        batch["task"] = [task]

        preprocessed = self.preprocessor(batch)
        if self.seed is not None:
            torch.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)
        raw_chunk = self.policy.predict_action_chunk(preprocessed)[:, : self.policy.config.n_action_steps]
        # Postprocessor returns world-frame 23D actions via unnormalizer + world_actions_processor
        world_chunk = self.postprocessor(raw_chunk)
        world_np = world_chunk[0].detach().float().cpu().numpy()

        # Also extract unnormalized chunk-local 23D actions from step 0 of postprocessor if available
        unnorm_step = self.postprocessor.steps[0]
        local_chunk = unnorm_step({"action": raw_chunk.clone()})["action"]
        local_np = local_chunk[0].detach().float().cpu().numpy()
        elapsed_ms = (time.time() - t0) * 1000.0
        return world_np, local_np, elapsed_ms


def run_self_test(engine: Pi05Engine, dataset_root: Path):
    import cv2
    import pyarrow.parquet as pq

    table = pq.read_table(dataset_root / "data/chunk-000/file-000.parquet")
    ep_idx = table["episode_index"].to_numpy()
    frame_idx = table["frame_index"].to_numpy()
    states = np.stack(table["observation.state"].to_pylist()).astype(np.float32)

    caps = {}
    for cam in ("head", "left", "right"):
        vp = dataset_root / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
        caps[cam] = cv2.VideoCapture(str(vp))

    # Load ground-truth local actions23 for episode 0 (near)
    gt_npz = np.load(dataset_root.parent / "actions23/near.npz")
    gt_local = gt_npz["action"]  # [391, 50, 23]

    print("\n=== Self-Test on Episode 0 (near) Isaac Sim renders ===", flush=True)
    for f in (0, 60, 120, 180, 240, 300):
        row = int(np.where((ep_idx == 0) & (frame_idx == f))[0][0])
        imgs = {}
        for cam in ("head", "left", "right"):
            caps[cam].set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, bgr = caps[cam].read()
            assert ok, f"Failed to read frame {f} from {cam}"
            imgs[cam] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        world_chunk, local_chunk, ms = engine.predict(imgs, states[row], task="酒店捡垃圾")
        gt = gt_local[f]
        # Compare key signals at step 0 and step 29 (+1.0s)
        err_rxyz_0 = np.linalg.norm(local_chunk[0, 11:14] - gt[0, 11:14])
        err_rxyz_29 = np.linalg.norm(local_chunk[29, 11:14] - gt[29, 11:14])
        err_lxyz_0 = np.linalg.norm(local_chunk[0, 1:4] - gt[0, 1:4])
        print(
            f"frame={f:3d} ({f/30:4.1f}s) | {ms:6.1f} ms | "
            f"R_tcp_err(t+0)={err_rxyz_0*100:5.1f}cm, (t+1s)={err_rxyz_29*100:5.1f}cm | "
            f"L_tcp_err(t+0)={err_lxyz_0*100:5.1f}cm | "
            f"R_grip pred[0,29]=({local_chunk[0,10]:.2f},{local_chunk[29,10]:.2f}) vs gt=({gt[0,10]:.2f},{gt[29,10]:.2f}) | "
            f"base_dx(t+1s) pred={local_chunk[29,20]:+.3f} vs gt={gt[29,20]:+.3f}",
            flush=True,
        )
        print(
            f"   world R_tcp[0]={np.round(world_chunk[0,11:14], 3)} -> [29]={np.round(world_chunk[29,11:14], 3)} | "
            f"state R_tcp={np.round(states[row, 36:39], 3)} | "
            f"world base[0]={np.round(world_chunk[0,20:23], 3)} -> [29]={np.round(world_chunk[29,20:23], 3)}",
            flush=True,
        )
    for cap in caps.values():
        cap.release()


def serve(engine: Pi05Engine, host: str, port: int):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path != "/predict":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            imgs = {}
            for cam in ("head", "left", "right"):
                b = base64.b64decode(req["images"][cam])
                h, w = req["image_shape"]
                imgs[cam] = np.frombuffer(b, dtype=np.uint8).reshape(h, w, 3)
            state64 = np.asarray(req["state64"], dtype=np.float32)
            task = req.get("task", "酒店捡垃圾")
            world_np, local_np, ms = engine.predict(imgs, state64, task=task)
            resp = json.dumps(
                {
                    "world_chunk": world_np.tolist(),
                    "local_chunk": local_np.tolist(),
                    "elapsed_ms": ms,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = HTTPServer((host, port), Handler)
    print(f"[Pi05Engine] Serving on http://{host}:{port}", flush=True)
    server.serve_forever()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18055)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--self-test", type=Path, default=None)
    args = p.parse_args()

    engine = Pi05Engine(args.checkpoint, device=args.device, disable_crop=True, seed=args.seed)
    if args.self_test is not None:
        run_self_test(engine, args.self_test)
    else:
        serve(engine, args.host, args.port)


if __name__ == "__main__":
    main()
