"""Command line: ``python -m llm_planner run|show|replay|note|check``."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import experiment as ex
from .data import TARGETS
from .planners import POLICIES, POLICY_LABELS, OllamaPlanner
from .surrogates import DEFAULT_EPOCHS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm_planner", description="LLM-planned active learning with DKGP and GPR surrogates.")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run experiments (finished runs are skipped)")
    r.add_argument("--policy", nargs="+", choices=POLICIES, default=["llm"],
                   help="llm = LLM planner chooses the driver per block; dkgp / gpr = that model drives throughout")
    r.add_argument("--seeds", nargs="+", type=int, default=[0], help="run seeds (each sets the random initial pixels)")
    r.add_argument("--beta", type=float, default=5.0, help="exploration weight in mu - beta*sigma (both models)")
    r.add_argument("--n-initial", type=int, default=ex.N_INITIAL)
    r.add_argument("--n-acquisitions", type=int, default=ex.N_ACQUISITIONS)
    r.add_argument("--patch-size", type=int, default=20, help="DKGP image-patch edge in pixels")
    r.add_argument("--target", choices=TARGETS, default="defect",
                   help="response map: defect (default), no_defect (same map without the defect), von_mat (stored map)")
    r.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="training epochs per model fit")
    r.add_argument("--first-driver", choices=("dkgp", "gpr"), default="dkgp", help="llm policy: driver of the first block")
    r.add_argument("--first-block", type=int, default=5, help="llm policy: length of the first block")
    r.add_argument("--model", default="gpt-oss:120b", help="llm policy: Ollama model name")
    r.add_argument("--host", default="http://localhost:11434", help="llm policy: Ollama server")
    r.add_argument("--think", default="medium", help="llm policy: reasoning effort (low / medium / high)")
    r.add_argument("--equal-sections", action="store_true",
                   help="llm policy: tell the planner that the packet's sections are in no particular order and have "
                        "equal weight (stored under the tag 'equal_sections')")
    r.add_argument("--data-path", type=Path, default=None)
    r.add_argument("--results-dir", type=Path, default=None)
    r.add_argument("--n-jobs", type=int, default=8)
    r.add_argument("--force", action="store_true", help="recompute even if a record exists")
    g = r.add_argument_group("human input (llm policy only; optional; the run never waits for it)")
    g.add_argument("--guidance", default=None, help="standing guidance text shown to the planner at every decision")
    g.add_argument("--guidance-file", type=Path, default=None, help="read the standing guidance from a text file")
    g.add_argument("--live", action="store_true",
                   help="read live notes and answers from each run's seed=NNN.human.txt and keep seed=NNN.live.txt updated")
    g.add_argument("--schedule", type=Path, default=None,
                   help='JSON file of timed input, e.g. [{"at": 45, "note": "..."}, {"at": 60, "answer": "..."}]')
    g.add_argument("--tag", default=None, help="results sub-folder suffix (default 'human' when human input is enabled)")

    s = sub.add_parser("show", help="print the blocks of a saved run")
    s.add_argument("--policy", choices=POLICIES, default="llm")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--patch-size", type=int, default=20)
    s.add_argument("--target", choices=TARGETS, default="defect",
                   help="response map: defect (default), no_defect (same map without the defect), von_mat (stored map)")
    s.add_argument("--tag", default=None, help="e.g. 'human' for runs made with human input")
    s.add_argument("--results-dir", type=Path, default=None)

    f = sub.add_parser("replay", help="recompute both models' maps after every measurement of saved runs")
    f.add_argument("--policy", nargs="+", choices=POLICIES, default=list(POLICIES))
    f.add_argument("--seeds", nargs="+", type=int, default=[0])
    f.add_argument("--patch-size", type=int, default=20)
    f.add_argument("--target", choices=TARGETS, default="defect",
                   help="response map: defect (default), no_defect (same map without the defect), von_mat (stored map)")
    f.add_argument("--tag", default=None)
    f.add_argument("--results-dir", type=Path, default=None)
    f.add_argument("--n-jobs", type=int, default=8)
    f.add_argument("--force", action="store_true")

    n = sub.add_parser("note", help="send a note (or an answer) to a running llm run started with --live")
    n.add_argument("text")
    n.add_argument("--answer", action="store_true", help="the text answers the planner's open question")
    n.add_argument("--seed", type=int, default=0)
    n.add_argument("--patch-size", type=int, default=20)
    n.add_argument("--target", choices=TARGETS, default="defect",
                   help="response map: defect (default), no_defect (same map without the defect), von_mat (stored map)")
    n.add_argument("--tag", default="human")
    n.add_argument("--results-dir", type=Path, default=None)

    c = sub.add_parser("check", help="check that the Ollama server and model are available")
    c.add_argument("--model", default="gpt-oss:120b")
    c.add_argument("--host", default="http://localhost:11434")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "check":
        names = OllamaPlanner(model=args.model, host=args.host).available_models()
        print("models on", args.host + ":", ", ".join(names))
        print(f"{args.model}: {'available' if args.model in names else 'NOT INSTALLED'}")
        return 0 if args.model in names else 1
    if args.command == "replay":
        for path in ex.replay_many(args.policy, args.seeds, n_jobs=args.n_jobs, results_dir=args.results_dir,
                                   patch_size=args.patch_size, tag=args.tag, target=args.target, force=args.force):
            print(path)
        return 0
    if args.command == "note":
        notes_file, live_file = ex.human_paths("llm", args.seed, args.results_dir, args.patch_size, args.tag, args.target)
        notes_file.parent.mkdir(parents=True, exist_ok=True)
        with open(notes_file, "a") as fh:
            fh.write(("answer: " if args.answer else "") + " ".join(args.text.split()) + "\n")
        print("added to", notes_file, "(read at the next block boundary)")
        if live_file.is_file():
            print("\n" + live_file.read_text())
        return 0
    if args.command == "show":
        arrays, log = ex.load_run(args.policy, args.seed, args.results_dir, args.patch_size, args.tag, args.target)
        print(f"{POLICY_LABELS[args.policy]}, seed {args.seed}: {len(log['blocks'])} blocks, "
              f"{log['wall_seconds'] / 60:.1f} min, final pool RMSE dkgp {arrays['rmse_pool_dkgp'][-1]:.4f} "
              f"gpr {arrays['rmse_pool_gpr'][-1]:.4f}")
        for b in log["blocks"]:
            o = b["outcome"]
            print(f"\nblock {b['block']:2d}  driver {b['driver']:4s}  length {b['length']:2d}  "
                  f"err dkgp {o['mean_abs_err_dkgp']}  err gpr {o['mean_abs_err_gpr']}  regions {o['regions_measured']}")
            if log["policy"] == "llm":
                print("   hypothesis :", b["hypothesis"])
                print("   expectation:", b["expectation"])
        human = log.get("human", {})
        if human.get("enabled"):
            print("\nhuman input")
            print("   standing guidance:", human["standing_guidance"])
            for note in human["notes"]:
                print(f"   note at measurement {note['at_measurement']}: {note['note']}")
            for q in human["questions"]:
                print(f"   question at measurement {q['asked_at_measurement']}: {q['question']}\n      -> {q['answer'] or 'unanswered'}")
        return 0
    standing = args.guidance_file.read_text() if args.guidance_file else args.guidance
    schedule = json.loads(args.schedule.read_text()) if args.schedule else None
    human = {"standing": standing, "schedule": schedule, "live": args.live} if (standing or schedule or args.live) else None
    paths = ex.run_many(args.policy, args.seeds, n_jobs=args.n_jobs, results_dir=args.results_dir, force=args.force,
                        human=human, tag=args.tag,
                        planner_options={"model": args.model, "host": args.host, "think": args.think,
                                         **({"equal_sections": True} if args.equal_sections else {})},
                        data_path=args.data_path, patch_size=args.patch_size, target=args.target, beta=args.beta, n_initial=args.n_initial,
                        n_acquisitions=args.n_acquisitions, epochs=args.epochs, first_driver=args.first_driver,
                        first_block=args.first_block)
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
