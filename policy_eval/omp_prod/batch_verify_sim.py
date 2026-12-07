"""Bake USD, run clearance checks, and run 6-gate physics verification on a batch of MQ03 cases."""
import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path


def verify_one(case_dir: Path, repo_root: Path, py: str):
    t0 = time.time()
    name = case_dir.name
    if not (case_dir / "execution.npz").exists():
        return {"name": name, "passed": False, "error": "missing execution.npz"}
    try:
        subprocess.run(
            [py, str(repo_root / "planned_pick/bake.py"), "--case-dir", str(case_dir)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        subprocess.run(
            [py, str(repo_root / "retarget_pick/check_clearance.py"), str(case_dir)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        subprocess.run(
            [py, str(repo_root / "retarget_pick/check_trial.py"), str(case_dir)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        res = json.loads((case_dir / "result.json").read_text())
        res["name"] = name
        res["verify_s"] = round(time.time() - t0, 1)
        return res
    except subprocess.CalledProcessError as e:
        return {
            "name": name,
            "passed": False,
            "error": (e.stderr.decode(errors="ignore") or e.stdout.decode(errors="ignore"))[-400:],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("/tmp/omp-mq03-v12"))
    parser.add_argument("--cases-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    case_dirs = sorted(p for p in args.cases_dir.iterdir() if p.is_dir() and (p / "plan.npz").exists())
    py = sys.executable
    results = []
    todo_dirs = []
    for cd in case_dirs:
        if args.skip_existing and (cd / "result.json").exists():
            r = json.loads((cd / "result.json").read_text())
            r["name"] = cd.name
            results.append(r)
        else:
            todo_dirs.append(cd)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(verify_one, cd, args.repo_root, py) for cd in todo_dirs]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            if r.get("passed"):
                print(
                    f"[PASS] {r['name']}: lift={r['lift_cm_at_7s']:.1f}cm "
                    f"bilat={r['carry_bilateral_fraction']*100:.0f}% "
                    f"elbow={r['max_elbow_error_degrees_vs_demo']:.1f}deg "
                    f"speed={r['last_half_sec_max_speed_m_s']:.4f}m/s ({r['verify_s']}s)",
                    flush=True,
                )
            else:
                gates = {k: v for k, v in r.get("checks", {}).items() if not v}
                print(
                    f"[FAIL] {r['name']}: checks={gates} lift={r.get('lift_cm_at_7s',-1):.1f}cm "
                    f"speed={r.get('last_half_sec_max_speed_m_s',-1):.4f} err={r.get('error','')[:120]}",
                    flush=True,
                )

    results.sort(key=lambda x: x["name"])
    passed = [r["name"] for r in results if r.get("passed")]
    summary = {
        "total": len(results),
        "passed_count": len(passed),
        "pass_rate": round(len(passed) / max(len(results), 1), 4),
        "passed_cases": passed,
        "results": results,
    }
    out = args.cases_dir / "sim_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSUMMARY: {len(passed)}/{len(results)} passed -> {out}", flush=True)


if __name__ == "__main__":
    main()
