"""One active-learning run under a policy, plus saving, loading and running many in parallel."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .data import load_problem, project_root
from .evidence import build_packet, region_index, rnd
from .human import make_human
from .planners import BLOCK_MAX, BLOCK_MIN, POLICY_LABELS, make_planner, system_prompt, validate_decision
from .surrogates import DEFAULT_EPOCHS, FIT_SETTINGS, MODELS, fit_predict, proposals

SCHEMA_VERSION = 5          # 5: choice of response map (target); 4: optional human channel
N_INITIAL, N_ACQUISITIONS = 20, 100


def run_experiment(seed: int, policy: str = "llm", *, planner_options: Optional[dict] = None, planner=None,
                   human=None, problem: Optional[dict] = None, data_path: Optional[Path] = None, patch_size: int = 20,
                   target: str = "defect", beta: float = 5.0, n_initial: int = N_INITIAL, n_acquisitions: int = N_ACQUISITIONS,
                   first_driver: str = "dkgp", first_block: int = BLOCK_MIN, epochs: int = DEFAULT_EPOCHS,
                   on_block: Optional[Callable[[dict], None]] = None) -> dict:
    """Run one experiment: ``n_initial`` random pixels, then ``n_acquisitions`` measurements.

    policy
        ``"llm"``  - an LLM names the driver and length of every block of 5-10 measurements. The first
        block is driven by ``first_driver`` for ``first_block`` measurements, because no prediction
        errors exist before any measurement is made.
        ``"dkgp"`` - the image-patch DKGP drives every measurement.
        ``"gpr"``  - the coordinate GPR drives every measurement.

    Under every policy both models are refit after each measurement and both predict each new pixel
    before it is measured, so the records are comparable across policies.

    human
        Optional human input for the ``"llm"`` policy: a ``HumanChannel`` or a dict of its arguments
        (``standing``, ``notes_file``, ``schedule``, ``live_file``). The run never waits for a person;
        ``None`` (default) leaves the planner's instructions and evidence exactly as without the feature.
    target
        The response map: ``"defect"`` (default), ``"no_defect"`` (the same map without the injected defect)
        or ``"von_mat"`` (the stored defect-free map, extracted with other settings). See ``data.response_map``.
    planner
        A ready planner object, used instead of building one from ``policy`` (for tests and custom backends).

    Returns ``{"arrays": ..., "log": ...}`` (see ``save_run``).
    """
    import torch

    torch.set_num_threads(1)
    planner = planner or make_planner(policy, **(planner_options or {}))
    human = make_human(human) if planner.uses_llm else None
    problem = problem or load_problem(data_path, patch_size, target)
    y, n_pool = problem["y"], len(problem["y"])
    betas = {m: float(beta) for m in MODELS}
    reg, cells = region_index(problem["coords"])
    selected = np.random.default_rng(seed).permutation(n_pool)[:n_initial].tolist()
    records: List[dict] = []
    blocks: List[dict] = []
    decisions: List[dict] = []
    rmse = {m: [] for m in MODELS}
    rmse_core = {m: [] for m in MODELS}
    rmse_defect = {m: [] for m in MODELS}
    t_start = time.time()

    def score(fields):                                   # evaluation only: uses the full response map
        for m in MODELS:
            err = fields[m][0] - y
            rmse[m].append(float(np.sqrt(np.mean(err ** 2))))
            rmse_core[m].append(float(np.sqrt(np.mean(err[problem["core_mask"]] ** 2))))
            rmse_defect[m].append(float(np.sqrt(np.mean(err[problem["defect_mask"]] ** 2))))

    fields = fit_predict(problem, selected, seed, epochs)
    score(fields)
    if planner.uses_llm:
        decision = {"driver": first_driver, "block_length": min(first_block, n_acquisitions),
                    "hypothesis": "start of run: no prediction errors yet", "expectation": ""}
    else:
        decision = validate_decision(planner.decide({})[0], n_acquisitions)
    done = 0
    while done < n_acquisitions:
        driver, length = decision["driver"], int(decision["block_length"])
        block_records = []
        for _ in range(length):
            idx = proposals(*fields[driver], betas[driver], selected, k=1)[0]
            pred = {m: float(fields[m][0][idx]) for m in MODELS}          # both predict before the measurement
            sigma = {m: float(fields[m][1][idx]) for m in MODELS}
            measured = float(y[idx])                                      # the measurement
            rec = {"n": len(selected) + 1, "idx": int(idx), "driver": driver, "measured": measured, "pred": pred,
                   "sigma": sigma, "abs_err": {m: abs(measured - pred[m]) for m in MODELS}, "block": len(blocks) + 1}
            records.append(rec)
            block_records.append(rec)
            selected.append(int(idx))
            done += 1
            fields = fit_predict(problem, selected, seed, epochs)         # both models learn the new value
            score(fields)
        visited: Dict[str, int] = {}
        for r in block_records:
            visited[cells[reg[r["idx"]]]["region"]] = visited.get(cells[reg[r["idx"]]]["region"], 0) + 1
        block = {"block": len(blocks) + 1, "driver": driver, "length": length,
                 "hypothesis": decision["hypothesis"], "expectation": decision["expectation"],
                 "outcome": {"mean_abs_err_dkgp": rnd(np.mean([r["abs_err"]["dkgp"] for r in block_records])),
                             "mean_abs_err_gpr": rnd(np.mean([r["abs_err"]["gpr"] for r in block_records])),
                             "regions_measured": visited,
                             "lowest_measured_in_block": rnd(min(r["measured"] for r in block_records))}}
        if decision.get("fallback"):
            block["fallback"] = True
        blocks.append(block)
        if on_block:
            on_block(block)
        budget_left = n_acquisitions - done
        if budget_left == 0:
            break
        if not planner.uses_llm:
            decision = validate_decision(planner.decide({})[0], budget_left)
            continue
        packet = build_packet(problem, selected, n_initial, records, blocks, fields, betas, driver, budget_left)
        if human is not None:
            human.poll(len(selected))                    # whatever has arrived by now; never waits
            packet["human"] = human.packet_section()
        try:
            decision, meta = planner.decide(packet)
        except Exception as exc:                          # no valid reply: keep the driver for a short block
            meta = {"error": repr(exc), "attempts": exc.args[1]["attempts"] if len(exc.args) > 1 else []}
            decision = {"driver": driver, "block_length": min(BLOCK_MIN, budget_left), "fallback": True,
                        "hypothesis": "no valid planner decision: previous driver kept", "expectation": ""}
        decisions.append({"after_block": len(blocks), "n_measured": len(selected), "packet": packet,
                          "decision": decision, "meta": meta})
        if human is not None:
            human.ask(decision.get("question_for_human"), len(selected))
            human.write_live(live_status(policy, seed, len(selected), n_initial + n_acquisitions, block, decision, human))

    return {
        "arrays": {
            "selected_idx": np.asarray(selected, dtype=np.int32),          # n_initial random, then in order
            "driver_per_step": np.array([MODELS.index(r["driver"]) for r in records], dtype=np.int8),   # 0 dkgp, 1 gpr
            "block_per_step": np.array([r["block"] for r in records], dtype=np.int16),
            "measured": np.array([r["measured"] for r in records]),
            **{f"pred_{m}": np.array([r["pred"][m] for r in records]) for m in MODELS},
            **{f"sigma_{m}": np.array([r["sigma"][m] for r in records]) for m in MODELS},
            **{f"abs_err_{m}": np.array([r["abs_err"][m] for r in records]) for m in MODELS},
            **{f"rmse_pool_{m}": np.array(rmse[m]) for m in MODELS},       # entry k: after n_initial + k measurements
            **{f"rmse_core_{m}": np.array(rmse_core[m]) for m in MODELS},
            **{f"rmse_defect_{m}": np.array(rmse_defect[m]) for m in MODELS},   # the whole defect region (disc)
            **{f"final_mean_{m}": fields[m][0] for m in MODELS},
            **{f"final_std_{m}": fields[m][1] for m in MODELS},
        },
        "log": {"schema": SCHEMA_VERSION, "seed": int(seed), "policy": policy, "planner": planner.describe(),
                "beta": betas, "n_initial": int(n_initial), "n_acquisitions": int(n_acquisitions),
                "first_driver": first_driver if planner.uses_llm else None,
                "first_block": first_block if planner.uses_llm else None,
                "epochs": int(epochs), "patch_size": problem["patch_size"], "target": problem.get("target", "defect"),
                "data_path": problem["data_path"],
                "models": list(MODELS), "fit_settings": FIT_SETTINGS,
                "system_prompt": system_prompt(human is not None, getattr(planner, "equal_sections", False))
                if planner.uses_llm else None,
                "human": human.record() if human is not None else {"enabled": False},
                "blocks": blocks, "decisions": decisions, "wall_seconds": round(time.time() - t_start, 1)},
    }


def live_status(policy: str, seed: int, n_measured: int, n_total: int, block: dict, decision: dict, human) -> str:
    """Text of the status file a human can watch while a run with the human channel is going."""
    o = block["outcome"]
    lines = [f"{POLICY_LABELS.get(policy, policy)}, seed {seed}: {n_measured} of {n_total} pixels measured",
             "",
             f"Last block ({block['block']}): driver {block['driver']}, {block['length']} measurements, "
             f"mean error dkgp {o['mean_abs_err_dkgp']} / gpr {o['mean_abs_err_gpr']}, regions {o['regions_measured']}",
             f"Next block: driver {decision['driver']}, {decision['block_length']} measurements",
             f"Hypothesis: {decision['hypothesis']}",
             f"Expectation: {decision['expectation']}",
             ""]
    q = human.open_question()
    lines.append(f"OPEN QUESTION from the planner: {q['question']}" if q else "No open question.")
    if human.notes_file:
        lines += ["", f"To add a note, append a line to: {human.notes_file}",
                  "To answer the open question, append a line starting with 'answer:'",
                  "Input is read at the next block boundary. The run does not wait for it."]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- records on disk
def default_results_dir(patch_size: int = 20, target: str = "defect") -> Path:
    """``<project>/analysis/llm_planner_results/patch<P>`` (``patch<P>_<target>`` for a target other than
    ``"defect"``); <project> is the folder holding ``Model Data/``."""
    name = f"patch{int(patch_size)}" + ("" if target == "defect" else f"_{target}")
    return project_root() / "analysis" / "llm_planner_results" / name


def run_paths(policy: str, seed: int, results_dir: Optional[Path] = None, patch_size: int = 20,
              tag: Optional[str] = None, target: str = "defect") -> Tuple[Path, Path]:
    """Record paths. Runs with a ``tag`` (for example ``"human"``) are kept apart in ``<policy>_<tag>/``."""
    d = Path(results_dir or default_results_dir(patch_size, target)) / (f"{policy}_{tag}" if tag else policy)
    return d / f"seed={seed:03d}.npz", d / f"seed={seed:03d}.log.json"


def human_paths(policy: str, seed: int, results_dir: Optional[Path] = None, patch_size: int = 20,
                tag: Optional[str] = "human", target: str = "defect") -> Tuple[Path, Path]:
    """(file the human appends notes and answers to, status file the run keeps up to date)."""
    npz, _ = run_paths(policy, seed, results_dir, patch_size, tag, target)
    return npz.with_suffix(".human.txt"), npz.with_suffix(".live.txt")


def save_run(out: dict, policy: str, seed: int, results_dir: Optional[Path] = None, tag: Optional[str] = None) -> Path:
    """Write ``<results_dir>/<policy>[_<tag>]/seed=NNN.npz`` (arrays) and ``.log.json`` (blocks, decisions, settings)."""
    npz, log = run_paths(policy, seed, results_dir, out["log"]["patch_size"], tag, out["log"].get("target", "defect"))
    npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = npz.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **out["arrays"])
    log.write_text(json.dumps(out["log"], indent=1))
    tmp.replace(npz)
    return npz


def load_run(policy: str, seed: int, results_dir: Optional[Path] = None, patch_size: int = 20,
             tag: Optional[str] = None, target: str = "defect") -> Tuple[dict, dict]:
    """Return (arrays, log) of a saved run."""
    npz, log = run_paths(policy, seed, results_dir, patch_size, tag, target)
    with np.load(npz, allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files}
    return arrays, json.loads(log.read_text())


def fields_path(policy: str, seed: int, results_dir: Optional[Path] = None, patch_size: int = 20,
                tag: Optional[str] = None, target: str = "defect") -> Path:
    return run_paths(policy, seed, results_dir, patch_size, tag, target)[0].with_suffix(".fields.npz")


def replay_fields(policy: str, seed: int, *, results_dir: Optional[Path] = None, patch_size: int = 20,
                  tag: Optional[str] = None, target: str = "defect", data_path: Optional[Path] = None,
                  force: bool = False) -> Path:
    """Recompute both models' predicted maps after every measurement of a saved run.

    A run record keeps only the final maps. This refits both models along the recorded measurements (no
    planner calls) and writes ``seed=NNN.fields.npz`` with ``mean_dkgp`` and ``mean_gpr``, each of shape
    (n_acquisitions + 1, n_pool): row k is the map after n_initial + k measurements. With these, any
    region or metric can be evaluated at every step. The replay is checked against the run's stored
    whole-pool RMSE curve.
    """
    import torch

    torch.set_num_threads(1)
    out = fields_path(policy, seed, results_dir, patch_size, tag, target)
    if out.exists() and not force:
        return out
    arrays, log = load_run(policy, seed, results_dir, patch_size, tag, target)
    problem = load_problem(data_path, patch_size, log.get("target", "defect"))
    n0, sel = int(log["n_initial"]), arrays["selected_idx"].tolist()
    means = {m: [] for m in MODELS}
    for k in range(len(sel) - n0 + 1):
        fields = fit_predict(problem, sel[:n0 + k], int(log["seed"]), int(log["epochs"]))
        for m in MODELS:
            means[m].append(fields[m][0].astype(np.float32))
    for m in MODELS:
        rmse = np.sqrt(np.mean((np.array(means[m], dtype=float) - problem["y"]) ** 2, axis=1))
        if not np.allclose(rmse, arrays[f"rmse_pool_{m}"], rtol=1e-4, atol=1e-6):
            raise RuntimeError(f"replay of {policy} seed {seed} does not reproduce the stored {m} RMSE curve")
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **{f"mean_{m}": np.array(means[m]) for m in MODELS})
    tmp.replace(out)
    return out


def load_fields(policy: str, seed: int, results_dir: Optional[Path] = None, patch_size: int = 20,
                tag: Optional[str] = None, target: str = "defect") -> Dict[str, np.ndarray]:
    """Per-step maps written by ``replay_fields``: {"dkgp": (steps + 1, n_pool), "gpr": (steps + 1, n_pool)}."""
    with np.load(fields_path(policy, seed, results_dir, patch_size, tag, target), allow_pickle=False) as d:
        return {m: d[f"mean_{m}"].astype(float) for m in MODELS}


def replay_many(policies: Sequence[str], seeds: Sequence[int], *, n_jobs: int = 8, **kwargs) -> List[Path]:
    """``replay_fields`` for every (policy, seed) pair, in parallel processes. Finished ones are skipped."""
    from joblib import Parallel, delayed

    tasks = [(p, s) for p in policies for s in seeds]
    return Parallel(n_jobs=min(n_jobs, max(len(tasks), 1)), backend="loky", verbose=5)(
        delayed(replay_fields)(p, s, **kwargs) for p, s in tasks)


def run_or_load(seed: int, policy: str, *, results_dir: Optional[Path] = None, force: bool = False,
                human: Optional[dict] = None, tag: Optional[str] = None, **kwargs) -> Path:
    """Run one (policy, seed) experiment unless its record exists. Returns the path of the .npz record.

    ``human`` (llm policy only) enables the human channel: a dict with any of ``standing`` (text),
    ``schedule`` (list of timed notes / answers) and ``live`` (True to read notes and answers from the
    run's ``seed=NNN.human.txt`` file and keep ``seed=NNN.live.txt`` up to date). Such runs are stored
    under the tag ``"human"`` unless another ``tag`` is given, so they never mix with unguided runs.
    Likewise, runs with ``planner_options={"equal_sections": True}`` are stored under ``"equal_sections"``.
    """
    patch_size, target = kwargs.get("patch_size", 20), kwargs.get("target", "defect")
    if policy != "llm":
        human = None
    if tag is None:                                    # runs with a changed setup never mix with the plain ones
        parts = (["human"] if human is not None else []) + \
                (["equal_sections"] if policy == "llm" and (kwargs.get("planner_options") or {}).get("equal_sections") else [])
        tag = "_".join(parts) or None
    npz, log = run_paths(policy, seed, results_dir, patch_size, tag, target)
    if npz.exists() and log.exists() and not force:
        return npz
    channel = None
    if human is not None:
        notes_file, live_file = human_paths(policy, seed, results_dir, patch_size, tag, target)
        use_files = bool(human.get("live"))
        channel = {"standing": human.get("standing"), "schedule": human.get("schedule"),
                   "notes_file": notes_file if use_files else None, "live_file": live_file if use_files else None}
        if use_files:
            notes_file.parent.mkdir(parents=True, exist_ok=True)
            if not notes_file.exists():
                notes_file.write_text("# One line per note. Start a line with 'answer:' to answer the planner's open question.\n")
    return save_run(run_experiment(seed, policy, human=channel, **kwargs), policy, seed, results_dir, tag)


def run_many(policies: Sequence[str], seeds: Sequence[int], *, n_jobs: int = 8, results_dir: Optional[Path] = None,
             force: bool = False, planner_options: Optional[dict] = None, human: Optional[dict] = None,
             tag: Optional[str] = None, **kwargs) -> List[Path]:
    """Run every (policy, seed) pair in parallel processes; finished runs are skipped.

    ``planner_options`` and ``human`` apply to the ``"llm"`` policy only. Other keyword arguments go to
    ``run_experiment``.
    """
    from joblib import Parallel, delayed

    results_dir = Path(results_dir or default_results_dir(kwargs.get("patch_size", 20), kwargs.get("target", "defect")))
    tasks = [(s, p) for p in policies for s in seeds]
    return Parallel(n_jobs=min(n_jobs, max(len(tasks), 1)), backend="loky", verbose=5)(
        delayed(run_or_load)(s, p, results_dir=results_dir, force=force,
                             planner_options=planner_options if p == "llm" else None,
                             human=human if p == "llm" else None, tag=tag if p == "llm" else None, **kwargs)
        for s, p in tasks)
