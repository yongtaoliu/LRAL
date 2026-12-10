"""The evidence packet shown to the planner at a block boundary. Built from measured pixels only."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .surrogates import MODELS, proposals

GRID = 3    # regional summaries use a GRID x GRID partition of the pool


def region_index(coords: np.ndarray) -> Tuple[np.ndarray, List[dict]]:
    """Assign every pool pixel to a cell of the GRID x GRID partition; return (cell index, cell descriptions)."""
    y, x = coords[:, 0], coords[:, 1]
    ye = np.linspace(y.min(), y.max() + 1, GRID + 1)
    xe = np.linspace(x.min(), x.max() + 1, GRID + 1)
    iy = np.clip(np.searchsorted(ye, y, side="right") - 1, 0, GRID - 1)
    ix = np.clip(np.searchsorted(xe, x, side="right") - 1, 0, GRID - 1)
    rows, cols = ["bottom", "middle", "top"], ["left", "center", "right"]
    cells = [{"region": f"{rows[j]}-{cols[i]}",
              "x_range": [int(np.ceil(xe[i])), int(np.ceil(xe[i + 1]) - 1)],
              "y_range": [int(np.ceil(ye[j])), int(np.ceil(ye[j + 1]) - 1)]}
             for j in range(GRID) for i in range(GRID)]
    return iy * GRID + ix, cells


def rnd(v, nd: int = 3):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def build_packet(problem: dict, selected: Sequence[int], n_initial: int, records: List[dict], blocks: List[dict],
                 fields: Dict[str, Tuple[np.ndarray, np.ndarray]], beta: Dict[str, float],
                 current_driver: str, budget_left: int) -> dict:
    """Assemble the planner's evidence.

    ``records`` holds one entry per experiment after the initial ones, each with both models' predictions
    made before the measurement. ``fields`` are both models' current (mean, std) over the pool. The response
    ``problem["y"]`` is read only at measured pixels.
    """
    coords, y = problem["coords"], problem["y"]
    reg, cells = region_index(coords)
    sel = np.asarray(list(selected), dtype=int)
    unmeasured = np.setdiff1d(np.arange(len(y)), sel)
    xy = lambda i: [int(coords[i, 1]), int(coords[i, 0])]
    name = lambda i: cells[reg[i]]["region"]

    initial = [{"xy": xy(i), "region": name(i), "measured": rnd(y[i])} for i in sel[:n_initial]]
    history = [{"n": r["n"], "xy": xy(r["idx"]), "driver": r["driver"], "measured": rnd(r["measured"]),
                "pred_dkgp": rnd(r["pred"]["dkgp"]), "pred_gpr": rnd(r["pred"]["gpr"]),
                "abs_err_dkgp": rnd(r["abs_err"]["dkgp"]), "abs_err_gpr": rnd(r["abs_err"]["gpr"])}
               for r in records]

    diff = np.abs(fields["dkgp"][0] - fields["gpr"][0])
    regional = []
    for c, cell in enumerate(cells):
        rs = [r for r in records if reg[r["idx"]] == c]
        un = unmeasured[reg[unmeasured] == c]
        inside = sel[reg[sel] == c]
        regional.append({
            **cell,
            "n_measured": int(len(inside)), "n_unmeasured": int(len(un)), "n_with_errors": len(rs),
            "mean_abs_err_dkgp": rnd(np.mean([r["abs_err"]["dkgp"] for r in rs])) if rs else None,
            "mean_abs_err_gpr": rnd(np.mean([r["abs_err"]["gpr"] for r in rs])) if rs else None,
            "dkgp_better_in": int(sum(r["abs_err"]["dkgp"] < r["abs_err"]["gpr"] for r in rs)),
            "gpr_better_in": int(sum(r["abs_err"]["gpr"] < r["abs_err"]["dkgp"] for r in rs)),
            "lowest_measured": rnd(y[inside].min()) if len(inside) else None,
            "mean_disagreement_unmeasured": rnd(diff[un].mean()) if len(un) else None,
        })

    top = unmeasured[np.argsort(-diff[unmeasured], kind="stable")[:5]]
    disagreement = [{"xy": xy(i), "region": name(i), "pred_dkgp": rnd(fields["dkgp"][0][i]),
                     "pred_gpr": rnd(fields["gpr"][0][i])} for i in top]

    nxt = {}
    for m in MODELS:
        other = MODELS[1 - MODELS.index(m)]
        mean, std = fields[m]
        nxt[m] = [{"xy": xy(i), "region": name(i), "pred": rnd(mean[i]), "sigma": rnd(std[i], 4),
                   "other_model_pred": rnd(fields[other][0][i])} for i in proposals(mean, std, beta[m], sel, k=3)]

    return {
        "run_state": {"n_measured": int(len(sel)), "n_initial_random": int(n_initial), "budget_left": int(budget_left),
                      "current_driver": current_driver, "beta": {m: beta[m] for m in MODELS},
                      "lowest_measured_so_far": rnd(y[sel].min()), "lowest_measured_xy": xy(int(sel[np.argmin(y[sel])])),
                      "mean_abs_err_all_scored": {m: rnd(np.mean([r["abs_err"][m] for r in records])) if records else None
                                                  for m in MODELS}},
        "notebook": blocks,
        "initial_measurements": initial,
        "error_history": history,
        "regional_summary": regional,
        "largest_disagreements_unmeasured": disagreement,
        "next_proposals": nxt,
    }
