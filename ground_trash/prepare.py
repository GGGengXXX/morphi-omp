"""Extract a matched LeRobot v3 clip, with per-episode camera calibration."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

DATA = Path("/mnt/data/cpfs/b5/post_train_data/lijixiang/ground_trash/raw/ground_trash_DC-20260924-004_gen1110_ep28")
START, STOP, STRIDE = 1020, 1440, 2
VIEWS = ["head", "right"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    r, out = args.dataset, args.output
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((r / "meta/info.json").read_text())
    ep = pq.read_table(next((r / "meta/episodes").glob("chunk-000/*.parquet")), filters=[("episode_index", "=", 0)]).to_pylist()[0]
    data = pq.read_table(r / info["data_path"].format(chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"]),
                         filters=[("episode_index", "=", 0)]).sort_by("frame_index")
    indices = np.arange(START, STOP, STRIDE)
    assert np.array_equal(np.asarray(data["frame_index"]), np.arange(ep["length"]))
    def column(key):
        return np.stack(data[key].to_pylist())[indices]
    t = column("timestamp")
    assert np.max(np.abs(t - indices / info["fps"])) < .001
    np.savez_compressed(out / "measured.npz", frames=indices, timestamps=t, joints=column("observation.state.position"),
                        names=info["features"]["observation.state.position"]["names"], odometry=column("observation.odom_vehicle_absolute"))
    extr = json.loads(ep["calibration_extrinsic"])["sources"]["1"]["extrinsic"]["positions"]
    intr = json.loads(ep["calibration_intrinsic"])["channels"]
    meta = {"dataset": str(r), "episode": 0, "mcap_id": str(ep["mcap_id"]), "task": ep["taskDetail"],
            "source_fps": info["fps"], "start": START, "stop_exclusive": STOP, "stride": STRIDE,
            "robot_version": info["main_version"], "cameras": {}}
    for view in VIEWS:
        key = f"observation.images.{view}_undistorted"
        prefix = f"videos/{key}/"
        path = r / info["video_path"].format(video_key=key, chunk_index=ep[prefix+"chunk_index"], file_index=ep[prefix+"file_index"])
        camera = "head" if view == "head" else "right_hand"
        pose = next(x for x in extr[camera]["transforms"] if x["target_frame"] == "camera4")
        meta["cameras"][view] = {"path": str(path), "offset_s": ep[prefix+"from_timestamp"], "T_camera_link": pose,
                                  "intrinsics": intr[f"/{camera}/camera4/encoded"]["undistortion"]}
        cap = cv2.VideoCapture(str(path))
        offset = round(ep[prefix+"from_timestamp"]*info["fps"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, offset + START)
        frames_dir = out / ("real_" + view)
        frames_dir.mkdir(exist_ok=True)
        for f in range(START, STOP):
            if not cap.grab():
                raise RuntimeError(f"Missing {view} frame {f}")
            if (f - START) % STRIDE == 0:
                ok, image = cap.retrieve()
                assert ok and image.shape[:2] == (1080, 1080)
                cv2.imwrite(str(frames_dir / f"{f:04}.jpg"), cv2.resize(image, (540,540),interpolation=cv2.INTER_AREA))
        cap.release()
    (out / "source.json").write_text(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
