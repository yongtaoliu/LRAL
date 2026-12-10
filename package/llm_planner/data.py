"""The measurement problem: candidate pixels, each model's inputs, and the shared response."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np

DATA_FILE = "Model Data/cur_mat_analysis_with_defect.npz"   # structural image as measured (no defect signature)
DATA_ENV = "LLM_PLANNER_DATA"
DEFECT_WEIGHT_MIN = 0.01      # the injection was applied where its weight exceeds this

#: Response maps a run can be made on (``load_problem(target=...)``).
TARGETS = ("defect", "no_defect", "von_mat")
# How ``von_mat_defect`` was produced from the I-V curves, needed to rebuild the matching map without the defect:
I_REF = 2e-11                                           # current (A) at which the turn-on voltage is read
SAVGOL_WINDOW, SAVGOL_POLY = 15, 3                      # smoothing of the curves along voltage
DIODE_IS, DIODE_N, DIODE_T, DIODE_VON = 5e-12, 8.0, 300.0, 0.1   # the injected diode-like defect current


def find_data_path(start: Optional[Path] = None) -> Path:
    """Locate the data file: $LLM_PLANNER_DATA if set, else ``DATA_FILE`` in ``start`` or any parent."""
    if os.environ.get(DATA_ENV):
        return Path(os.environ[DATA_ENV]).resolve()
    start = Path(start or Path.cwd()).resolve()
    for root in [start, *start.parents]:
        if (root / DATA_FILE).is_file():
            return root / DATA_FILE
    raise FileNotFoundError(f"{DATA_FILE!r} not found in {start} or its parents; pass data_path or set ${DATA_ENV}")


def project_root(data_path: Optional[Path] = None) -> Path:
    """The folder that holds ``Model Data/`` (results are written beneath it by default)."""
    return Path(data_path or find_data_path()).resolve().parent.parent


def normalize(x: np.ndarray) -> np.ndarray:
    """Min-max normalization to [0, 1], ignoring non-finite values."""
    x = np.asarray(x, dtype=float)
    lo = np.nanmin(x)
    span = np.nanmax(x) - lo
    return np.zeros_like(x) if span == 0 else (x - lo) / span


def turn_on_voltage(vdc: np.ndarray, curves: np.ndarray, i_ref: float = I_REF) -> np.ndarray:
    """Voltage at which each curve first crosses ``i_ref`` (linear interpolation); the top voltage if it never does."""
    vdc, c = np.asarray(vdc, dtype=float), np.asarray(curves, dtype=float) - i_ref
    cross = c[..., :-1] * c[..., 1:] <= 0
    k = np.argmax(cross, axis=-1)[..., None]
    c0, c1 = np.take_along_axis(c, k, -1)[..., 0], np.take_along_axis(c, k + 1, -1)[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = vdc[k[..., 0]] - c0 * (vdc[k[..., 0] + 1] - vdc[k[..., 0]]) / (c1 - c0)
    return np.where(cross.any(axis=-1), v, vdc.max())


def response_map(data, target: str = "defect") -> np.ndarray:
    """The turn-on voltage map a run is made on, in volts.

    ``"defect"``     ``von_mat_defect``: the map with the injected defect (the default).
    ``"no_defect"``  the same map without the defect. The defect was added to the I-V curves as a diode-like
                     current scaled by ``defect_weight``; subtracting it from the stored curves and reading the
                     turn-on voltage with the same settings gives a map that is identical to ``"defect"`` away
                     from the defect.
    ``"von_mat"``    the stored ``von_mat``. It has no defect either, but was extracted with other settings
                     (lower current threshold, different smoothing), so it differs from the other two everywhere.
    """
    if target == "defect":
        return np.asarray(data["von_mat_defect"], dtype=float)
    if target == "von_mat":
        return np.asarray(data["von_mat"], dtype=float)
    if target != "no_defect":
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    from scipy.signal import savgol_filter

    vdc = np.asarray(data["vdc"], dtype=float)
    curves = np.asarray(data["cur_mat_defect"], dtype=float)
    stored = np.asarray(data["von_mat_defect"], dtype=float)
    if not np.allclose(turn_on_voltage(vdc, curves), stored, rtol=0, atol=1e-9):
        raise RuntimeError("the stored defect map is not reproduced from the stored curves; cannot rebuild the map without the defect")
    k_b, q = 1.380649e-23, 1.602176634e-19
    excess = np.clip(q * np.maximum(vdc - DIODE_VON, 0) / (DIODE_N * k_b * DIODE_T), -100, 100)
    i_defect = savgol_filter(DIODE_IS * (np.exp(excess) - 1), SAVGOL_WINDOW, SAVGOL_POLY, mode="interp")
    weight = np.asarray(data["defect_weight"], dtype=float)
    return turn_on_voltage(vdc, curves - weight[:, :, None] * i_defect)


def load_problem(data_path: Optional[Path] = None, patch_size: int = 20, target: str = "defect") -> dict:
    """Build the pool and both models' inputs.

    ``target`` chooses the response map: ``"defect"`` (default), ``"no_defect"`` or ``"von_mat"``; see
    ``response_map``. The image, the pool and both models' inputs are the same for every target.

    The pool is every pixel around which a ``patch_size`` x ``patch_size`` patch of the structural image
    fits (31 x 31 = 961 pixels for 20 x 20 patches on the 50 x 50 image). Each pool pixel has

      * one DKGP input: its flattened image patch,
      * one GPR input:  its (x, y) coordinate scaled to [0, 1],
      * one response:   the normalized turn-on voltage, shared by both models.

    Returns a dict with ``X`` ({"dkgp": (n, patch_size**2), "gpr": (n, 2)}), ``y`` (n,), ``coords`` (n, 2)
    as (row=y, col=x) pixels, ``struc`` (the image), and two evaluation-only masks that are never shown to
    a planner:

      * ``defect_mask``: the defect region, a disc around the injected feature's centre that holds every
        pixel where the injection was applied (weight > 0.01; radius ``defect_radius`` pixels around
        ``defect_center`` = (x, y)). The response is measurably lowered throughout it.
      * ``core_mask``: the feature's core only (injection weight above half its maximum).

    For the targets without the defect the masks mark where the defect is in the ``"defect"`` map.
    """
    from engagegp.utils import get_grid_coords, get_subimages

    path = Path(data_path) if data_path is not None else find_data_path()
    with np.load(path) as data:
        struc = np.asarray(data["struc"], dtype=float)
        response = response_map(data, target)
        weight = np.asarray(data["defect_weight"], dtype=float)
        affine = (float(data["struc_norm_min"]), float(data["struc_norm_span"])) if "struc_norm_min" in data.files else None
    img = (struc - affine[0]) / affine[1] if affine else normalize(struc)
    patches, coords, _ = get_subimages(img, get_grid_coords(img, step=1), patch_size)
    patches = patches[:, :, :, 0]
    coords = np.asarray(coords, dtype=int)
    values = response[coords[:, 0], coords[:, 1]]
    ok = np.isfinite(values) & np.all(np.isfinite(patches), axis=(1, 2))
    patches, coords, values = patches[ok], coords[ok], values[ok]
    h, w = struc.shape
    if len(coords) != (h - patch_size + 1) * (w - patch_size + 1):
        raise RuntimeError(f"unexpected pool size {len(coords)} for patch_size={patch_size}")
    wts = weight[coords[:, 0], coords[:, 1]]
    cy, cx = np.unravel_index(int(np.argmax(weight)), weight.shape)
    dist = np.hypot(coords[:, 1] - cx, coords[:, 0] - cy)
    radius = float(np.hypot(*(np.argwhere(weight > DEFECT_WEIGHT_MIN) - (cy, cx)).T).max())   # farthest injected pixel
    return {
        "X": {"dkgp": patches.reshape(len(coords), -1).astype(float),
              "gpr": coords[:, [1, 0]].astype(float) / np.array([w - 1, h - 1], dtype=float)},
        "y": normalize(values),
        "coords": coords,
        "struc": struc,
        "core_mask": wts > 0.5 * wts.max(),
        "defect_mask": dist <= radius,
        "defect_center": (int(cx), int(cy)),
        "defect_radius": radius,
        "patch_size": int(patch_size),
        "target": target,
        "data_path": str(path),
    }
