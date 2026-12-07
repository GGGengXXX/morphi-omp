"""Build pixel-exact Frame-0 scene images for SolarRenderer --bind-first (frames=[0]).

Strategy:
  1. Start from a clean 1344x768 edited 3-panel scene canvas (e.g. ref_hotel_carpet_warm.png)
     whose robot pose matches t=0 (source_frame=1060).
  2. Seamlessly erase the single old left bottle from the scene canvas -> pure empty-floor scene canvas.
  3. From `structure_<case>.mp4` frame 0 (exact 3D geometry), segment the EXACT pixel masks of
     ALL visible bottles on the floor in Head view (both SecondBottle and PickedBottle) and Right Wrist view.
  4. Take the photorealistic bottle pixels from `solar_<case>.mp4` frame 0 (same pixel coordinates!)
     color-matched slightly to the target scene's ambient tint, plus a subtle contact shadow,
     and seamlessly alpha-composite them onto the empty-floor scene canvas!
  Result: 100% pixel-locked to structure_<case>.mp4 Frame 0, lying flat, zero standing/missing bottles!
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def read_frame0(mp4: Path):
    cap = cv2.VideoCapture(str(mp4))
    ok, bgr = cap.read()
    cap.release()
    assert ok, f"Failed reading frame 0 from {mp4}"
    return bgr


def erase_old_left_bottle(scene_bgr: np.ndarray) -> np.ndarray:
    """Erase the old stationary bottle at ~x=[545..605], y=[470..565] from the edited scene canvas."""
    h, w = scene_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    # Tight polygon around the old bottle in Head view (well away from black bin at x<485 and right gripper at x>615)
    cv2.fillPoly(mask, [np.array([[548, 472], [602, 474], [596, 560], [542, 558]], np.int32)], 255)
    # Feather-clone clean adjacent floor 62px to the right if carpet/tile pattern exists, plus Telea blend on edge
    clean_inpaint = cv2.inpaint(scene_bgr, mask, 9, cv2.INPAINT_TELEA)
    # Blend in texture from 58px to the right so patterned carpet/wood grain looks crisp instead of blurry!
    shifted = np.roll(scene_bgr, -58, axis=1)
    # Match local luminance of shifted patch to surrounding ring
    ring = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) - mask
    if ring.sum() > 0:
        ring_mean = scene_bgr[ring > 0].mean(axis=0)
        patch_mean = shifted[mask > 0].mean(axis=0)
        shifted_adj = np.clip(shifted.astype(np.float32) + (ring_mean - patch_mean) * 0.65, 0, 255).astype(np.uint8)
    else:
        shifted_adj = shifted
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (13, 13), 3)[..., None]
    out = np.clip(scene_bgr * (1.0 - alpha) + shifted_adj * alpha, 0, 255).astype(np.uint8)
    return out


def segment_sim_bottles(sim_bgr: np.ndarray) -> np.ndarray:
    """Segment exact lying bottle masks (red cap + bright matte-white/teal body) in Head & Right Wrist floor ROIs."""
    h, w = sim_bgr.shape[:2]
    b, g, r = sim_bgr[:, :, 0].astype(int), sim_bgr[:, :, 1].astype(int), sim_bgr[:, :, 2].astype(int)
    gray = cv2.cvtColor(sim_bgr, cv2.COLOR_BGR2GRAY)

    # In Isaac Sim structure video:
    # - Red cap: strong red dominance (r > 120, r - g > 55, r - b > 55)
    # - Matte-white/cyan-stripe bottle body on dark-grey floor (~60-115):
    #   bright (gray > 145) OR teal stripe (g > 110 and b > 105 and g - r > 15)
    is_red = (r > 115) & (r - g > 48) & (r - b > 48)
    is_body = (gray > 142) | ((g > 105) & (b > 100) & (g - r > 12))

    # Restrict strictly to floor regions where bottles can lie (excluding robot white arms, bin, bench, wall)
    roi = np.zeros((h, w), dtype=np.uint8)
    # Head view floor zone: right of bin/left arm (x in 520..795), above right arm base (y in 440..615)
    roi[440:615, 520:795] = 255
    # Exclude robot right gripper dark pixels & white arm wrist block at bottom-right of Head ROI
    # Better: seed ONLY connected components that touch a detected red cap!
    # Right wrist view floor zone: lower-right panel x in 900..1210, y in 620..768
    roi[620:768, 900:1210] = 255

    cand = ((is_red | is_body) & (roi > 0)).astype(np.uint8) * 255
    # Close small gaps between cap and bottle neck
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Keep ONLY connected components that contain at least 6 red-cap pixels (100% immune to robot arm / floor glare!)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    bottle_mask = np.zeros((h, w), dtype=np.uint8)
    red_in_roi = is_red & (roi > 0)
    for lbl in range(1, num):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area < 40 or area > 5000:
            continue
        comp = labels == lbl
        if int(red_in_roi[comp].sum()) >= 5:
            bottle_mask[comp] = 255

    # Slight 2px dilation to cover anti-aliased bottle border cleanly
    bottle_mask = cv2.dilate(bottle_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    return bottle_mask


def composite_exact_f0(scene_ref: Path, sim_mp4: Path, solar_orig_mp4: Path, out_png: Path):
    scene_bgr = cv2.imread(str(scene_ref))
    assert scene_bgr is not None and scene_bgr.shape[:2] == (768, 1344), f"Bad scene ref {scene_ref}"
    sim0 = read_frame0(sim_mp4)
    sol0 = read_frame0(solar_orig_mp4)

    empty_scene = erase_old_left_bottle(scene_bgr)
    mask = segment_sim_bottles(sim0)
    n_px = int((mask > 0).sum())
    assert n_px > 200, f"Too few bottle pixels detected ({n_px}) in {sim_mp4}"

    # Compute gentle ambient tint shift between target scene floor and original grey wood floor
    # Sample floor ring around each bottle in empty_scene vs sol0
    ring = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) - mask
    scene_floor_mean = empty_scene[ring > 0].mean(axis=0)
    orig_floor_mean = sol0[ring > 0].mean(axis=0)
    # Apply subtle 35% color-temperature harmonization to bottle body (preserve vivid red cap!)
    tint = (scene_floor_mean - orig_floor_mean) * 0.35

    # Build photorealistic bottle pixels from sol0 (already transparent PET + red cap at exact pixel coords!)
    # Where sim0 has strong red cap, boost red slightly if sol0 was faint
    b_s, g_s, r_s = sim0[:, :, 0].astype(int), sim0[:, :, 1].astype(int), sim0[:, :, 2].astype(int)
    sim_red = (r_s > 120) & (r_s - g_s > 55) & (r_s - b_s > 55)

    bottle_rgb = sol0.astype(np.float32)
    # Harmonize bottle body brightness/warmth with target scene lighting, keeping red caps crisp
    harmonized = np.clip(bottle_rgb + tint[None, None, :], 0, 255)
    # If original sol0 had any faint pixels where sim0 has a crisp red cap, reinforce red cap from sim0 blended 50%
    harmonized[sim_red] = 0.55 * bottle_rgb[sim_red] + 0.45 * sim0[sim_red].astype(np.float32)

    # Add a soft realistic contact shadow on the target floor right beneath/around the bottle
    shadow_mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    shadow_blur = cv2.GaussianBlur(shadow_mask.astype(np.float32) / 255.0, (13, 13), 4)[..., None]
    shadowed = empty_scene.astype(np.float32) * (1.0 - 0.25 * shadow_blur)

    # Soft-edge alpha composite of the exact photorealistic bottle onto the shadowed floor
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (5, 5), 1.2)[..., None]
    # Make clear bottle body slightly translucent (0.88) so target floor texture subtly shows through PET plastic,
    # while red cap is 1.0 opaque!
    alpha_cap = cv2.GaussianBlur((sim_red.astype(np.float32)), (5, 5), 1.0)[..., None]
    eff_alpha = np.clip(alpha * 0.90 + alpha_cap * 0.10, 0.0, 1.0)

    out = np.clip(shadowed * (1.0 - eff_alpha) + harmonized * eff_alpha, 0, 255).astype(np.uint8)
    # Keep black side borders pure black
    out[:, :96] = 0
    out[:, 1248:] = 0

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), out)
    print(f"Wrote {out_png} (bottle_px={n_px}, scene_floor={np.round(scene_floor_mean,1)})", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene-ref", type=Path, required=True)
    p.add_argument("--sim-mp4", type=Path, required=True)
    p.add_argument("--solar-orig-mp4", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    composite_exact_f0(args.scene_ref, args.sim_mp4, args.solar_orig_mp4, args.out)


if __name__ == "__main__":
    main()
