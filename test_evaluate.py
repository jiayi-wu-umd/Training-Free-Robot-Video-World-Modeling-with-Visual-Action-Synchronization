"""Checks of evaluate.py, the config files and the results folder. Runs on a CPU in seconds.

    python test_evaluate.py
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

import evaluate
import infer

ROOT = Path(__file__).resolve().parent


def test_metrics():
    torch.manual_seed(0)
    real = torch.rand(6, 48, 64, 3)
    same = evaluate.score_clip(real.clone(), real)
    assert same["psnr"] > 90 and abs(same["ssim"] - 1) < 1e-5

    # A uniform error of 0.1 gives an MSE of 0.01, that is 20 dB.
    pred = (real * 0.5 + 0.1).clamp(0, 1)
    shifted = real * 0.5
    assert abs(float(evaluate.psnr(pred, shifted).mean()) - 20.0) < 1e-3

    # An error only inside the mask leaves the PSNR outside it unbounded and lowers PSNR_r.
    mask = torch.zeros(6, 48, 64)
    mask[:, 10:30, 20:40] = 1
    pred = real.clone()
    pred[:, 10:30, 20:40] = 1 - pred[:, 10:30, 20:40]
    r = evaluate.score_clip(pred, real, mask)
    assert r["psnr_robot"] < r["psnr"] and r["frames_scored"] == 5
    assert float(evaluate.psnr(pred, real, 1 - mask).mean()) > 90

    # Frame 0 is the given initial frame and is not scored.
    pred = real.clone()
    pred[0] = 0
    assert evaluate.score_clip(pred, real)["psnr"] > 90

    # A prediction at 15 fps against a real video at 30 fps uses every second real frame.
    assert evaluate.nearest_frames(4, 15, 8, 30).tolist() == [0, 2, 4, 6]
    print("ok  metrics")


def test_bootstrap():
    rng = np.random.default_rng(1)
    gain = rng.normal(1.0, 0.5, size=200)
    r = evaluate.paired_bootstrap(gain)
    assert r["ci_lo"] < r["mean_diff"] < r["ci_hi"] and r["ci_lo"] > 0.8 and r["ci_hi"] < 1.2
    assert math.isclose(r["p_value"], 1 / 10001)  # no resample has the opposite sign

    none = evaluate.paired_bootstrap(rng.normal(0.0, 0.5, size=200))
    assert none["ci_lo"] < 0 < none["ci_hi"] and none["p_value"] > 0.05

    strata = np.repeat(["a", "b"], 100)
    s = evaluate.paired_bootstrap(gain, strata)
    assert abs(s["mean_diff"] - r["mean_diff"]) < 1e-12 and s["ci_lo"] > 0.8
    print("ok  paired bootstrap")


def test_configs():
    parser = argparse.ArgumentParser()
    for name, default in [("model", ""), ("width", 0), ("height", 0), ("frames", 0), ("fps", 0), ("steps", 0),
                          ("guidance", 0.0), ("shift", 0.0), ("hold", 0.0), ("release", 0.0), ("seed", 0)]:
        parser.add_argument("--" + name, default=default)
    parser.add_argument("--no-sync", action="store_true")

    fast = infer.load_config(ROOT / "configs/ours_fast_wan22.yaml", parser)
    assert (fast["hold"], fast["release"], fast["no_sync"]) == (0.45, 0.75, False)
    assert (fast["steps"], fast["guidance"], fast["shift"]) == (40, 3.5, 3.0)
    assert fast["frames"] == infer.num_valid_frames(fast["frames"])
    plain = infer.load_config(ROOT / "configs/no_action_wan22.yaml", parser)
    assert plain["no_sync"] is True and plain["seed"] == fast["seed"]

    hyper = yaml.safe_load((ROOT / "configs/report_hyperparameters.yaml").read_text(encoding="utf-8"))
    assert hyper["synchronization"]["ours_fast"] == {"hold": fast["hold"], "release": fast["release"]}
    wan = hyper["backbones"]["wan22_i2v_a14b"]
    assert (wan["steps"], wan["guidance"], wan["shift"]) == (fast["steps"], fast["guidance"], fast["shift"])
    print("ok  configs")


def test_results():
    numbers = json.loads((ROOT / "results/numbers.json").read_text(encoding="utf-8"))
    with open(ROOT / "results/main_results.csv", newline="", encoding="utf-8") as f:
        rows = {(r["scope"], r["method_key"]): r for r in csv.DictReader(f)}
    ours = rows[("Grippers (3 sets)", "tfr_ours_cosmos")]
    plain = rows[("Grippers (3 sets)", "tfr_v2w_cosmos")]
    assert abs(float(ours["psnr"]) - numbers["gripper.tfr_ours_cosmos.psnr"]) < 1e-4
    # The headline numbers of the report's main table.
    assert (round(float(plain["iou_ctrl"]), 3), round(float(ours["iou_ctrl"]), 3)) == (0.535, 0.750)
    assert (round(float(plain["kp_err"]), 2), round(float(ours["kp_err"]), 2)) == (8.11, 5.10)

    with open(ROOT / "results/criterion.csv", newline="", encoding="utf-8") as f:
        crit = [r for r in csv.DictReader(f) if r["variant"] == "ours" and r["backbone"] == "cosmos"]
    met = {r["scope"]: r["criterion_met"] for r in crit}
    sets = ["DROID", "HRDexDB-Robotiq", "Real world", "T-Rex", "HRDexDB-Allegro", "Xp-Teleop"]
    assert [met[s] for s in sets] == ["yes", "no", "yes", "yes", "no", "yes"]
    print("ok  results")


if __name__ == "__main__":
    test_metrics()
    test_bootstrap()
    test_configs()
    test_results()
    print("all checks passed")
