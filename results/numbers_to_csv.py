"""Write the CSV files of this folder from numbers.json.

    python results/numbers_to_csv.py

numbers.json holds every aggregate that the report's tables and text quote. This script
only reshapes it; it computes nothing new.
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCOPES = {
    "gripper": "Grippers (3 sets)", "dexhand": "Dexterous hands (3 sets)",
    "droid_short": "DROID", "hrdexdb_robotiq_short": "HRDexDB-Robotiq", "luey_short": "Real world",
    "trex_short": "T-Rex", "hrdexdb_allegro_short": "HRDexDB-Allegro", "xp_teleop_short": "Xp-Teleop",
}
METHODS = {  # key in numbers.json -> (group, name in the report)
    "cosmos3_fd": ("trained, action or state sequence", "Cosmos3-Nano action mode"),
    "ctrl_world": ("trained, action or state sequence", "Ctrl-World"),
    "irasim": ("trained, action or state sequence", "IRASim"),
    "dreamdojo": ("trained, latent actions from the real future video", "DreamDojo"),
    "mva": ("trained, rendered-body control (reference)", "Masked Visual Actions"),
    "cosmos_transfer_normal": ("trained, rendered-body control (reference)", "Cosmos3-Nano-Sim-Transfer"),
    "bl_funcontrol_normal": ("trained, rendered-body control (reference)", "Wan2.2-Fun-Control"),
    "bl_vace_normal": ("trained, rendered-body control (reference)", "VACE"),
    "ctrl_adapter": ("trained, rendered-body control (reference)", "Ctrl-Adapter"),
    "interdyn": ("trained, rendered-body control (reference)", "InterDyn"),
    "oscar": ("trained, skeleton or point tracks", "OSCAR"),
    "rynnworld": ("trained, skeleton or point tracks", "RynnWorld-Teleop"),
    "das": ("trained, skeleton or point tracks", "Diffusion as Shader"),
    "tesseract": ("trained, image and text only", "TesserAct"),
    "tfr_v2w_cosmos": ("training-free, frozen Cosmos3-Nano", "No action"),
    "tfr_composite": ("training-free, frozen Cosmos3-Nano", "Composite only (no video model)"),
    "tfr_sdedit50_cosmos": ("training-free, frozen Cosmos3-Nano", "SDEdit, sigma0 = 0.5"),
    "tfr_sdedit70_cosmos": ("training-free, frozen Cosmos3-Nano", "SDEdit, sigma0 = 0.7"),
    "tfr_sdedit90_cosmos": ("training-free, frozen Cosmos3-Nano", "SDEdit, sigma0 = 0.9"),
    "tfr_repaint_cosmos": ("training-free, frozen Cosmos3-Nano", "RePaint-style replacement"),
    "tfr_norelease_cosmos": ("training-free, frozen Cosmos3-Nano", "Synchronization without release"),
    "tfr_bestof4_cosmos": ("training-free, frozen Cosmos3-Nano", "Best of 4 samples of Ours-fast"),
    "tfr_oursfast_cosmos": ("ours, frozen Cosmos3-Nano", "Ours-fast"),
    "tfr_ours_cosmos": ("ours, frozen Cosmos3-Nano", "Ours"),
    "tfr_oursfast_cosmos_vac": ("ours, frozen Cosmos3-Nano", "Ours-fast + vacated-region handling"),
    "tfr_ours_cosmos_vac": ("ours, frozen Cosmos3-Nano", "Ours + vacated-region handling"),
    "tfr_v2w_wan14b": ("frozen Wan2.2-I2V-A14B", "No action"),
    "tfr_oursfast_wan14b": ("frozen Wan2.2-I2V-A14B", "Ours-fast"),
    "tfr_ours_wan14b": ("frozen Wan2.2-I2V-A14B", "Ours"),
    "funcontrol_ctl": ("composition with a trained control model", "Wan2.2-Fun-Control, our sampler"),
    "funcontrol_ctl_sync": ("composition with a trained control model", "Wan2.2-Fun-Control + synchronization"),
    "gt": ("reference", "Real video"),
}
METRICS = ["psnr", "ssim", "lpips", "tlpips", "fvd", "iou_ctrl", "nerr_ind", "nerr", "kp_err", "psnr_robot"]


def main():
    numbers = json.loads((HERE / "numbers.json").read_text(encoding="utf-8"))

    with open(HERE / "main_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scope", "group", "method", "method_key"] + METRICS)
        for scope, scope_name in SCOPES.items():
            for key, (group, name) in METHODS.items():
                values = [numbers.get(f"{scope}.{key}.{m}") for m in METRICS]
                if all(v is None for v in values):
                    continue
                w.writerow([scope_name, group, name, key] + ["" if v is None else f"{v:.4f}" for v in values])

    with open(HERE / "criterion.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "backbone", "scope", "units", "kp_err_no_action", "kp_err_ours", "relative_reduction",
                    "ci95_lo", "ci95_hi", "p_value", "delta_lpips", "criterion_met"])
        for key, v in numbers.items():
            if not key.startswith("crit."):
                continue
            _, variant, backbone, scope = key.split(".", 3)
            w.writerow([variant, backbone, SCOPES.get(scope, scope), v["n"], f"{v['noact']:.4f}", f"{v['ours']:.4f}",
                        f"{v['rel']:.4f}", f"{v['lo']:.4f}", f"{v['hi']:.4f}", f"{v['p']:.2g}", f"{v['lpips']:.4f}",
                        "yes" if v["met"] and v["lpips_ok"] else "no"])

    with open(HERE / "paired_differences.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method_a", "method_b", "metric", "units", "mean_diff_a_minus_b", "ci95_lo", "ci95_hi", "p_value"])
        for key, v in numbers.items():
            parts = key.split(".")
            if parts[0] != "tfb" or len(parts) != 4 or not isinstance(v, dict) or "mean_diff" not in v:
                continue
            a, b = (METHODS[k][1] if k in METHODS else k for k in parts[1:3])
            w.writerow([a, b, parts[3], v["n"], f"{v['mean_diff']:.4f}", f"{v['ci_lo']:.4f}", f"{v['ci_hi']:.4f}",
                        f"{v['p_value']:.2g}"])
    print("wrote main_results.csv, criterion.csv, paired_differences.csv")


if __name__ == "__main__":
    main()
