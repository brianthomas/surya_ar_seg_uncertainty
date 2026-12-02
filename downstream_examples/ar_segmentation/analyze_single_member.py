"""Per-frame metrics for ONE member of an inference root, against the truth masks.

`analyze_holdout_sections67.py` measures error from the ensemble-mean boundary and needs at
least two members (it divides by n-1 for the sample variance). This scores a single member
directly against truth, so a partially trained arm can be compared with one member of
another arm, AR by AR. Nothing here is an uncertainty: with one member there is no spread.

Reuses the engine's loaders and metrics unchanged, so a member scored here and in the engine
agrees on IoU / precision / recall exactly (the regression check in `--check` below).

    python analyze_single_member.py --infer_root <root> --member boot01 \
        --frames_csv <nc_dir>/frames.csv --out <root>/metrics_single_member.csv

Columns: binary metrics at p > 0.5; ERR = boundary ASSD / median / HD95 between the member's
p > 0.5 mask and the truth mask (px and arcsec); calibration twice -- on the pipeline's
"fired" region (p > 0.5, the k > 0 set of section 7 at n = 1) and on the full disk.
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from analyze_holdout_sections67 import (
    binary_metrics, boundary, calibration_bins, distance_summary, frame_metadata,
    load_probability, load_truth, plate_scale, probability_attrs, reliability_scores,
    surface_distances, THRESHOLD,
)


def score_frame(frame_dir: str, member: str, truth_path: str) -> dict:
    prob = load_probability(frame_dir, member)
    truth = load_truth(truth_path)
    pred = prob > THRESHOLD
    attrs = probability_attrs(frame_dir, member)
    arcsec_per_px, _, km_per_px = plate_scale(attrs["source_file"])

    row = {"epoch": attrs.get("epoch"), "val_iou": attrs.get("val_iou"),
           "truth_frac": float(truth.mean()), **binary_metrics(pred, truth)}

    # Truth plays the "ensemble" role of surface_distances: d_to_ens = member -> truth.
    b_truth = boundary(truth)
    if b_truth.any():
        d = distance_summary(*surface_distances(b_truth, distance_transform_edt(~b_truth), pred))
    else:
        d = distance_summary(None, None)
    row.update({f"err_{k}": v for k, v in d.items() if k != "pooled"})
    row["err_assd_arcsec"] = row["err_assd_px"] * arcsec_per_px
    row["err_assd_km"] = row["err_assd_px"] * km_per_px

    for name, region in (("fired", pred), ("disk", np.ones_like(pred))):
        bins = calibration_bins(prob, truth, region)
        s = reliability_scores(bins)
        pm, tm = prob[region], truth[region]
        row[f"brier_{name}"] = float(np.mean((pm - tm) ** 2)) if pm.size else np.nan
        row[f"bias_{name}"] = s["bias"]
        row[f"ece_{name}"] = s["ece"]
        row[f"mean_p_{name}"] = s["mean_p"]
    row["missed_frac_of_truth"] = (float(np.count_nonzero(truth & ~pred) / truth.sum())
                                   if truth.any() else np.nan)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--infer_root", required=True)
    ap.add_argument("--member", default="boot01")
    ap.add_argument("--frames_csv", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true",
                    help="Compare IoU/precision/recall to <infer_root>/metrics_member_frame.csv.")
    args = ap.parse_args()

    meta = frame_metadata(args.frames_csv, "")
    rows = []
    for frame, m in sorted(meta.items()):
        frame_dir = os.path.join(args.infer_root, frame)
        if not os.path.exists(os.path.join(frame_dir, f"prob_{args.member}.nc")):
            print(f"  {frame}: no prob_{args.member}.nc, skipping")
            continue
        r = score_frame(frame_dir, args.member, m["truth_path"])
        rows.append({"frame": frame, "harpnum": m["harpnum"], "member": args.member, **r})
        print(f"  {frame}  IoU {r['iou']:.4f}  ERR {r['err_assd_px']:7.2f} px  "
              f"Brier(fired) {r['brier_fired']:.4f}  bias(fired) {r['bias_fired']:+.4f}")
    df = pd.DataFrame(rows)

    out = args.out or os.path.join(args.infer_root, f"metrics_single_member_{args.member}.csv")
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")

    if args.check:
        ref = pd.read_csv(os.path.join(args.infer_root, "metrics_member_frame.csv"))
        ref = ref[ref.member == args.member].set_index("frame")
        mine = df.set_index("frame")
        for col in ("iou", "precision", "recall", "pred_frac"):
            diff = (mine[col] - ref.loc[mine.index, col]).abs().max()
            print(f"  check {col}: max |diff| vs engine = {diff:.3e}")
            assert diff < 1e-12, col


if __name__ == "__main__":
    main()
