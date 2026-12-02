"""Paired AR-by-AR comparison of two arms' section 6/7 caches over the same holdout cohort.

Reads only the CSVs `analyze_holdout_sections67.py` writes under each inference root, so it is
CPU-only and torch-free. Every test is a Wilcoxon signed-rank on per-AR (or per member-frame)
differences: the between-frame spread of these metrics dwarfs any between-arm shift, so
unpaired cohort means resolve nothing. Pairing is asserted, not assumed: each frame's
ground-truth positive fraction is a property of the masks alone and must be bit-identical.

    python compare_arms_sections67.py \
        --new /efs/bathomas/ar_seg_bootstrap/168hrs_stable_seed_diag_pxfix_infer_holdout_nonflaring30 \
        --old /efs/bathomas/ar_seg_bootstrap/168hrs_stable_seed_diag_infer_holdout_nonflaring30 \
        [--matched boot06 boot07 boot09 boot10] [--confound-pair <new_arm> <old_arm>]

`--matched` names the members whose pairs differ only in the factor under test (e.g. equal
epoch budgets); their member-level ASSD and IoU are then also compared separately. The ICC is
the one-way random-effects decomposition of the viewer notebooks (`icc_oneway`).
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

FRAME_METRICS = [
    ("UNCERTAINTY ASSD (px)", "boundary_assd_px", "{:.2f}"),
    ("  member ASSD sd (px)", "boundary_assd_sd_px", "{:.2f}"),
    ("  UNC median (px)", "boundary_median_px", "{:.2f}"),
    ("  UNC HD95 (px)", "boundary_hd95_px", "{:.1f}"),
    ("ERROR ASSD (px)", "boundary_error_assd_px", "{:.2f}"),
    ("  error median (px)", "boundary_error_median_px", "{:.2f}"),
    ("  error HD95 (px)", "boundary_error_hd95_px", "{:.1f}"),
    ("ERROR / UNCERTAINTY", "boundary_error_over_uncertainty", "{:.3f}"),
    ("Method A sigma_r mean (px)", "sigma_r_mean_px", "{:.2f}"),
    ("sigma_p on the boundary", "boundary_sigma_prob", "{:.4f}"),
    ("soft-mean IoU", "soft_iou", "{:.4f}"),
    ("  soft precision", "soft_precision", "{:.4f}"),
    ("  soft recall", "soft_recall", "{:.4f}"),
    ("member IoU sd", "member_iou_sd", "{:.4f}"),
    ("Brier", "brier", "{:.4f}"),
    ("bias (p-bar - observed)", "bias", "{:+.4f}"),
    ("ECE", "ece", "{:.4f}"),
    ("missed AR frac (k=0)", "missed_ar_frac", "{:.4f}"),
]


def icc_oneway(wide: pd.DataFrame) -> dict:
    """Frames x members one-way random effects, as in the viewer notebooks."""
    k_, m_ = wide.shape
    grand = wide.values.mean()
    frame_means = wide.mean(axis=1)
    ms_between = m_ * ((frame_means - grand) ** 2).sum() / (k_ - 1)
    ms_within = ((wide.values - frame_means.values[:, None]) ** 2).sum() / (k_ * (m_ - 1))
    var_between = max((ms_between - ms_within) / m_, 0.0)
    return dict(grand=grand, sigma_between=np.sqrt(var_between),
                sigma_within=np.sqrt(ms_within), icc=var_between / (var_between + ms_within))


def wilcoxon_row(new: pd.Series, old: pd.Series, fmt: str) -> str:
    d = (pd.to_numeric(new, errors="coerce") - pd.to_numeric(old, errors="coerce")).dropna()
    pv = stats.wilcoxon(d).pvalue if (d != 0).any() else np.nan
    return (f"{fmt.format(new.mean()):>10}{fmt.format(old.mean()):>10}"
            f"{fmt.format(d.mean()):>11}{fmt.format(d.median()):>11}"
            f"{int((d > 0).sum()):>4}/{int((d < 0).sum()):<3}{pv:>10.2e}"
            f"{'  *' if pv < 0.05 else ''}")


def load(root: str):
    frames = pd.read_csv(os.path.join(root, "metrics_frame.csv")).set_index("frame").sort_index()
    members = pd.read_csv(os.path.join(root, "metrics_member_frame.csv"))
    members = members[members.kind == "member"] if "kind" in members else members
    return frames, members


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", required=True, help="Inference root of the arm under test.")
    ap.add_argument("--old", required=True, help="Inference root of the baseline arm.")
    ap.add_argument("--matched", nargs="*", default=None,
                    help="Members whose pairs isolate the factor (e.g. equal epoch budgets).")
    ap.add_argument("--confound-pair", nargs=2, default=None, metavar=("NEW_ARM", "OLD_ARM"),
                    help="Print epoch_select.CONFOUND_NOTES for this (new, old) pair.")
    args = ap.parse_args()

    fn, mn = load(args.new)
    fo, mo = load(args.old)
    assert list(fn.index) == list(fo.index), "the two roots cover different frames"
    assert (fn.truth_frac.values == fo.truth_frac.values).all(), "truth_frac differs: not paired"
    nf = len(fn)
    print(f"new  {args.new}\nold  {args.old}")
    print(f"pairing OK: {nf} frames, truth_frac bit-identical; members new "
          f"{int(fn.n_members.iloc[0])}, old {int(fo.n_members.iloc[0])}")
    for tag, m in (("new", mn), ("old", mo)):
        print(f"  epochs {tag}: {m.groupby('member').epoch.first().to_dict()}")

    print(f"\n=== per-AR paired metrics (n={nf}, Wilcoxon signed-rank on new - old)")
    print(f"{'':<30}{'new':>10}{'old':>10}{'mean d':>11}{'median d':>11}{'up/down':>8}"
          f"{'p':>10}")
    print("-" * 92)
    for label, col, fmt in FRAME_METRICS:
        if col in fn and col in fo:
            print(f"{label:<30}{wilcoxon_row(fn[col], fo[col], fmt)}")
    print("* = p < 0.05")

    print("\n=== cohort summaries")
    for tag, f in (("new", fn), ("old", fo)):
        r = f.boundary_error_over_uncertainty
        print(f"  {tag}: UNC {f.boundary_assd_px.mean():.2f} +/- {f.boundary_assd_px.std(ddof=1):.2f}"
              f" (median {f.boundary_assd_px.median():.2f})  "
              f"ERR {f.boundary_error_assd_px.mean():.2f} +/- {f.boundary_error_assd_px.std(ddof=1):.2f}"
              f" (median {f.boundary_error_assd_px.median():.2f})")
        print(f"       ratio {r.mean():.2f} +/- {r.std(ddof=1):.2f} (median {r.median():.2f});"
              f" pooled mean-ERR/mean-UNC {f.boundary_error_assd_px.mean() / f.boundary_assd_px.mean():.2f};"
              f" ERR > UNC on {int((r > 1).sum())}/{nf}, > 2x on {int((r > 2).sum())}/{nf}")
        print(f"       under-confident (bias < 0) {int((f.bias < 0).sum())}/{nf}, "
              f"Wilcoxon on bias p {stats.wilcoxon(f.bias).pvalue:.2e}; "
              f"member-frames > 100 px ASSD: "
              f"{int(((mn if tag == 'new' else mo).assd_px > 100).sum())}")
    d_unc = fn.boundary_assd_px - fo.boundary_assd_px
    d_ratio = fn.boundary_error_over_uncertainty - fo.boundary_error_over_uncertainty
    print(f"  UNC widened on {int((d_unc > 0).sum())}/{nf} ARs; median relative change "
          f"{100 * (d_unc / fo.boundary_assd_px).median():+.1f}%")
    print(f"  ratio moved toward 1 on "
          f"{int(((fn.boundary_error_over_uncertainty - 1).abs() < (fo.boundary_error_over_uncertainty - 1).abs()).sum())}/{nf} ARs"
          f" (ratio fell on {int((d_ratio < 0).sum())}/{nf})")

    print("\n=== ICC of member ASSD about each arm's own ensemble boundary")
    for tag, m in (("new", mn), ("old", mo)):
        wide = m.pivot(index="frame", columns="member", values="assd_px").dropna()
        d = icc_oneway(wide)
        print(f"  {tag}: grand {d['grand']:.2f} px  sigma_between {d['sigma_between']:.2f} px  "
              f"sigma_within {d['sigma_within']:.2f} px  ICC {d['icc']:.3f}  "
              f"({wide.shape[0]} frames x {wide.shape[1]} members)")

    mm = mn.merge(mo, on=["frame", "member"], suffixes=("", "_old"))
    subsets = [("all members", mm)]
    if args.matched:
        mm["matched"] = mm.member.isin(args.matched)
        subsets += [(f"matched ({len(args.matched)})", mm[mm.matched]),
                    (f"unmatched ({mm[~mm.matched].member.nunique()})", mm[~mm.matched])]
    print("\n=== member-for-member (same replicate, same seed), paired over member-frames")
    print(f"{'subset / metric':<34}{'new':>10}{'old':>10}{'mean d':>11}{'median d':>11}"
          f"{'up/down':>8}{'p':>10}")
    for label, sub in subsets:
        for col, fmt in (("assd_px", "{:.2f}"), ("iou", "{:.4f}")):
            print(f"{label + ' ' + col:<34}{wilcoxon_row(sub[col], sub[col + '_old'], fmt)}"
                  f"   n={len(sub)}")

    if args.confound_pair:
        from epoch_select import CONFOUND_NOTES
        note = CONFOUND_NOTES.get(tuple(args.confound_pair))
        print("\nCONFOUND NOTE: " + (" ".join(note) if note else "none recorded for this pair"))


if __name__ == "__main__":
    main()
