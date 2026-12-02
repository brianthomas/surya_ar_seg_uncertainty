# Known issue: `hmi_v` is a raw Dopplergram dominated by spacecraft and solar rotation

**Status (as of 2026-12-02):** data defect in the released core-sdo cubes, confirmed on 45 cubes.
It is shared by the Surya pretraining data, so it is not a fine-tune error. An inference
ablation shows the AR model barely uses the channel, so the issue is **low priority**: no
correction is implemented and no `_vfix` training arm is planned. Every run in this repo used raw `hmi_v`.

Project notes, "ISSUE: RAW Doppler Image" tab:
[Surya AR Segmentation Uncertainty Project](https://docs.google.com/document/d/1GVrbnCDwwEGyLHXClR6vC4EOEQIsQRz58UGOySnoyHM/edit).

## Symptom

`hmi_v` holds `hmi.V_720s` line-of-sight velocity (m/s), reprojected but not corrected:

- The on-disk median equals the spacecraft radial velocity `obs_vr` (in the variable's
  `meta_0` header) to within 10–20 m/s on all 45 local cubes (`assets/infer_data` plus
  `assets/holdout_nc_nonflaring30` on /efs). `obs_vr` follows SDO's 24 h geosynchronous orbit and
  spans −2,946 to +3,044 m/s across these cubes.
- Solar rotation adds an east–west gradient of about 2.85 km/s. Off-disk pixels are exactly 0, so
  the limb steps by up to about 4 km/s.
- After the `scalers.yaml` transform (signum-log with scale 1e-2, then standard scaling) the
  on-disk mean is −1.69 to +1.53, set by orbit phase. Because the log flattens large values, the
  on-disk spread falls from about 1.0 when `obs_vr` ≈ 0 to 0.19–0.27 when |`obs_vr`| > 2 km/s. Real
  AR flows of a few hundred m/s lose 4–5× contrast at those times of day.

## Not specific to the fine-tune: pretraining used the same raw channel

- `assets/scalers.yaml` (fitted on the pretraining set, 33.6 billion pixels per channel) gives
  `hmi_v` signum-log mean +0.03, std 1.97, range −4.58..+4.55. The 45 raw local cubes give +0.05,
  2.10, −4.24..+4.57. A corrected channel would have std of about 1.0.
- The Surya paper (arXiv 2508.14112) describes reprojection, roll correction, radius fixing and
  the signum-log scaling for HMI, but no Doppler correction (no `obs_vr`, rotation or limb
  removal). Its Table 1 gives the V range as ±10⁴ m/s. About 100k of the paper's 123k characters
  (html version) were checked.

The fine-tune therefore sees the same input distribution the backbone was pretrained on. The patch
embedding is frozen under LoRA, so correcting `hmi_v` only at fine-tune time *creates* a mismatch
with the frozen embedding and with the scaler.

## Does it matter for AR segmentation? Barely (2026-12-02)

`hmi_v_ablation.py` runs `run_bootstrap_inference.py` with only `hmi_v` changed: `raw` (control),
`corr` (subtract `obs_vr` plus a per-frame least-squares rotation/limb surface fitted on quiet Sun,
off-disk 0), and `zero` (set to 0 after normalization). Model: `168hrs_stable_seed_diag_pxfix`
boot01 at epoch 3 (wandb `sdv0blyg`), on the 30 non-flaring holdout cubes. The `raw` rerun
reproduces the existing `prob_boot01.nc` bit for bit.

| Paired change vs raw (n=30) | corr | zero |
|---|---|---|
| IoU | +0.004 (p 0.04) | +0.003 (p 0.07) |
| Boundary ASSD | −0.5 px mean / +0.7 px median | +0.7 px |
| Precision / recall | −0.019 / +0.021 | −0.021 / +0.022 |
| `bias_fired` (over-confidence) | +0.021 | +0.024 |
| Predicted-AR pixels that flip | 7.5% (boundary rind) | 7.0% |

For scale, the pixel-shift fix moved ASSD by −14.9 px on the same cohort (see NOTES).
The raw model's error does not grow with |`obs_vr`| (Spearman rho −0.04 for ASSD, −0.27 for IoU,
p 0.15). `corr` ≈ `zero`, so the correction recovers no signal the model uses. Both only move the
channel off its training distribution, which slightly enlarges masks and raises over-confidence.

Caveats: one member at one epoch, and `corr`/`zero` are out-of-distribution for the frozen
embedding. These numbers bound the effect on *this* model; they do not measure what retraining
on corrected `hmi_v` would give.

## Fix options, if ever needed

1. **Preferred, upstream:** correct `hmi_v` in the dataset and refit its scaler before
   pretraining. Worth raising with the Surya / SuryaBench authors (NASA IMPACT).
2. **At a fine-tune retrain done for another reason:** subtract `obs_vr` (deterministic, from
   `hmi_v.attrs['meta_0']`). It must be applied identically in `HelioNetCDFDataset._read_channels`
   (training), `infer.py`, `infer_file.read_hc_file`/`normalize` and `run_bootstrap_inference.py`,
   behind a config flag like `fix_corner_scaling`.
3. The full rotation/limb fit is in `hmi_v_ablation.py` (`doppler_residual`). It gains nothing
   over option 2 for this model.

Do not drop the channel from `data.channels`: the pretrained patch embedding expects 13.

## Evidence

- Script: `hmi_v_ablation.py` (in this directory).
- Runner and logs: `/efs/bathomas/hmiv_ablation/run_ablation.sh`, `run.log`, `run2.log`, `run3.log`.
- Outputs: `/efs/bathomas/ar_seg_bootstrap/168hrs_stable_seed_diag_pxfix_infer_holdout_nonflaring30_hmiv_{raw,corr,zero}/`
  (`metrics_single_member_boot01.csv` in each; `hmi_v_fit.csv` in `corr`, which has the last
  12 frames only because the run was interrupted and resumed).
- Analysis: `/efs/bathomas/hmiv_ablation/analyze.py` → `analysis.log`, `pixel_level.csv`;
  scaler comparison `scaler_check.py`.
