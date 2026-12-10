"""LLM-planned active learning with two surrogate models.

Two surrogates share one response and are refit after every measurement: a deep-kernel GP on image
patches (``dkgp``) and a GP on pixel coordinates (``gpr``). One of them drives each measurement. Three
policies decide which:

    "llm"   an LLM planner names the driver for each block of 5-10 measurements
    "dkgp"  DKGP drives throughout
    "gpr"   GPR drives throughout

    >>> import llm_planner as lp
    >>> out = lp.run_experiment(seed=0, policy="llm")          # or "dkgp" / "gpr"
    >>> lp.run_many(["llm", "dkgp", "gpr"], seeds=[0, 1, 2, 3])
    >>> arrays, log = lp.load_run("llm", 0)

Optional human input for the "llm" policy (the run never waits for it):

    >>> lp.run_many(["llm"], [0], human={"standing": "prefer GPR near the ridges", "live": True})
"""
from .data import TARGETS, find_data_path, load_problem, project_root, response_map
from .evidence import build_packet, region_index
from .experiment import (N_ACQUISITIONS, N_INITIAL, default_results_dir, fields_path, human_paths, load_fields,
                         load_run, replay_fields, replay_many, run_experiment, run_many, run_or_load, run_paths, save_run)
from .human import HumanChannel
from .planners import (BLOCK_MAX, BLOCK_MIN, DECISION_SCHEMA, EQUAL_SECTIONS_PROMPT, HUMAN_PROMPT, POLICIES, POLICY_LABELS, SYSTEM_PROMPT,
                       FixedPlanner, OllamaPlanner, decision_schema, make_planner, system_prompt, validate_decision)
from .surrogates import DEFAULT_EPOCHS, FIT_SETTINGS, MODEL_LABELS, MODELS, fit_predict, proposals

__version__ = "0.1.0"
__all__ = ["EQUAL_SECTIONS_PROMPT", "TARGETS", "response_map", "load_fields", "replay_fields", "replay_many", "fields_path", "HumanChannel", "human_paths", "system_prompt", "decision_schema", "HUMAN_PROMPT", "run_experiment", "run_many", "run_or_load", "load_run", "save_run", "run_paths", "default_results_dir",
           "load_problem", "find_data_path", "project_root", "build_packet", "region_index", "fit_predict", "proposals",
           "make_planner", "OllamaPlanner", "FixedPlanner", "validate_decision", "POLICIES", "POLICY_LABELS", "MODELS",
           "MODEL_LABELS", "FIT_SETTINGS", "SYSTEM_PROMPT", "DECISION_SCHEMA", "BLOCK_MIN", "BLOCK_MAX", "N_INITIAL",
           "N_ACQUISITIONS", "DEFAULT_EPOCHS"]
