"""Inference-only ablation of the raw-Doppler `hmi_v` channel.

`hmi_v` in the released cubes is a raw Dopplergram: its on-disk level equals the spacecraft
radial velocity `obs_vr` (+-3 km/s over SDO's 24 h orbit) plus the solar-rotation gradient.
This runs `run_bootstrap_inference.main()` unchanged except for the `hmi_v` input:

    raw   current pipeline (control; must reproduce the existing prob_*.nc)
    corr  before normalization subtract obs_vr + a per-frame least-squares rotation/limb
          surface fitted on quiet Sun, and set off-disk pixels to 0
    zero  set hmi_v to 0 after normalization (the channel's standardized mean)

Every other channel is untouched. `corr` and `zero` are out-of-distribution for a model
trained on raw hmi_v (the patch embedding is frozen under LoRA), so a sensitivity measured
here bounds what a retrain could change; it does not give its sign.

    PYTHONPATH=../.. $PY hmi_v_ablation.py --hmi_v_mode corr --regime <r> --members boot01 \
        --nc_dir <dir> --output_root <root>
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

import run_bootstrap_inference as rbi

RSUN_PX = 976.0 / 0.6  # rsun_fix / 0.6"/px: every cube is rescaled to this disk
CENTER = 2047.5         # crpix 2048.5, 0-based
FIT_ROWS: list[dict] = []


def doppler_residual(v: np.ndarray, hmi_m: np.ndarray, obs_vr: float, b0_deg: float,
                     stride: int = 8) -> tuple[np.ndarray, dict]:
    """hmi_v minus obs_vr and a fitted rotation/limb surface; off-disk set to 0."""
    n = v.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    X = (xx - CENTER) / RSUN_PX
    Y = (yy - CENTER) / RSUN_PX
    r2 = X * X + Y * Y
    on = r2 < 0.99 ** 2
    Z = np.sqrt(np.clip(1 - r2, 0, 1))
    b0 = np.deg2rad(b0_deg)
    s2 = (Y * np.cos(b0) + Z * np.sin(b0)) ** 2  # sin^2(heliographic latitude)
    one_mu = 1 - Z
    basis = [np.ones_like(X), X, Y, X * s2, X * s2 * s2, one_mu, one_mu ** 2, one_mu ** 3]

    quiet = on & (np.abs(hmi_m) < 50) & (r2 < 0.97 ** 2)
    sub = np.zeros_like(quiet)
    sub[::stride, ::stride] = quiet[::stride, ::stride]
    A = np.stack([b[sub] for b in basis], 1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, v[sub].astype(np.float64) - obs_vr, rcond=None)

    model = obs_vr + sum(c * b for c, b in zip(coef, basis))
    out = np.where(on, v - model, 0.0).astype(np.float32)
    diag = {"obs_vr": obs_vr, "b0_deg": b0_deg, "coef_const": coef[0], "coef_rot_x": coef[1],
            "coef_y": coef[2], "quiet_resid_std": float(out[quiet].std()),
            "n_quiet_fit": int(sub.sum())}
    return out, diag


def make_reader(orig):
    def read(filepath, channels, *a, **kw):
        data, attrs = orig(filepath, channels, *a, **kw)
        iv, im = channels.index("hmi_v"), channels.index("hmi_m")
        with xr.open_dataset(filepath, engine="h5netcdf") as ds:
            va = ds["hmi_v"].attrs
            m0, m1 = json.loads(va["meta_0"]), json.loads(va["meta_1"])
        # hmi_m in `data` already has the loader's corner-scaling correction applied, so it
        # sits on the same grid as hmi_v (which that correction leaves alone).
        data[iv], diag = doppler_residual(data[iv], data[im], m0["obs_vr"], m1["hglt_obs"])
        FIT_ROWS.append({"file": os.path.basename(filepath), **diag})
        return data, attrs
    return read


def make_normalizer(orig):
    def norm(data, channels, scalers):
        ts = orig(data, channels, scalers)
        ts[channels.index("hmi_v")] = 0.0
        return ts
    return norm


def main():
    argv = sys.argv[1:]
    if "--hmi_v_mode" not in argv:
        raise SystemExit("--hmi_v_mode {raw,corr,zero} is required")
    i = argv.index("--hmi_v_mode")
    mode = argv[i + 1]
    del argv[i:i + 2]
    if mode not in ("raw", "corr", "zero"):
        raise SystemExit(f"bad --hmi_v_mode {mode!r}")

    if mode == "corr":
        rbi.read_hc_file = make_reader(rbi.read_hc_file)
    elif mode == "zero":
        rbi.normalize = make_normalizer(rbi.normalize)
    print(f"hmi_v_mode = {mode}")

    sys.argv = [sys.argv[0]] + argv
    rbi.main()

    if FIT_ROWS:
        root = argv[argv.index("--output_root") + 1]
        path = os.path.join(root, "hmi_v_fit.csv")
        pd.DataFrame(FIT_ROWS).to_csv(path, mode="a", header=not os.path.exists(path),
                                      index=False)
        print(f"Wrote {len(FIT_ROWS)} fit rows to {path}")


if __name__ == "__main__":
    main()
