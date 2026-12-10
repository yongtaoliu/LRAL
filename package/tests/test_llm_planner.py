"""Fast tests: no model fitting and no LLM calls. Run with ``pytest package/tests``."""
import json

import numpy as np
import pytest

import llm_planner as lp
from llm_planner.cli import build_parser


def toy_problem(side=12, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[10:10 + side, 10:10 + side]
    coords = np.column_stack([yy.ravel(), xx.ravel()])
    n = len(coords)
    return {"coords": coords, "y": rng.random(n), "core_mask": np.arange(n) < 3, "defect_mask": np.arange(n) < 9, "patch_size": 20, "data_path": "toy",
            "X": {"dkgp": rng.random((n, 4)), "gpr": rng.random((n, 2))}, "struc": np.zeros((50, 50))}


def toy_state(problem, n_initial=6, n_more=9, seed=1):
    rng = np.random.default_rng(seed)
    n = len(problem["y"])
    selected = rng.permutation(n)[:n_initial + n_more].tolist()
    fields = {m: (rng.random(n), rng.random(n) * 0.1) for m in lp.MODELS}
    records = []
    for k, idx in enumerate(selected[n_initial:]):
        pred = {m: float(rng.random()) for m in lp.MODELS}
        measured = float(problem["y"][idx])
        records.append({"n": n_initial + k + 1, "idx": idx, "driver": lp.MODELS[k % 2], "measured": measured, "pred": pred,
                        "sigma": {m: 0.1 for m in lp.MODELS}, "abs_err": {m: abs(measured - pred[m]) for m in lp.MODELS},
                        "block": 1})
    return selected, records, fields


def test_regions_partition_the_pool():
    coords = toy_problem(31)["coords"]
    reg, cells = lp.region_index(coords)
    assert len(cells) == 9 and set(reg) == set(range(9))
    for c, cell in enumerate(cells):
        inside = coords[reg == c]
        assert cell["x_range"][0] <= inside[:, 1].min() and inside[:, 1].max() <= cell["x_range"][1]
        assert cell["y_range"][0] <= inside[:, 0].min() and inside[:, 0].max() <= cell["y_range"][1]
    assert cells[0]["region"] == "bottom-left" and cells[8]["region"] == "top-right"


def test_packet_counts_and_no_leak():
    problem = toy_problem()
    selected, records, fields = toy_state(problem)
    packet = lp.build_packet(problem, selected, 6, records, [], fields, {"dkgp": 5.0, "gpr": 5.0}, "dkgp", 40)
    n = len(problem["y"])
    assert sum(r["n_measured"] for r in packet["regional_summary"]) == len(selected)
    assert sum(r["n_measured"] + r["n_unmeasured"] for r in packet["regional_summary"]) == n
    assert sum(r["n_with_errors"] for r in packet["regional_summary"]) == len(records)
    assert len(packet["initial_measurements"]) == 6 and len(packet["error_history"]) == len(records)
    lookup = {(int(c[1]), int(c[0])): i for i, c in enumerate(problem["coords"])}
    measured = set(selected)
    # every response value in the packet belongs to a measured pixel
    for row in packet["initial_measurements"] + packet["error_history"]:
        i = lookup[tuple(row["xy"])]
        assert i in measured and abs(row["measured"] - problem["y"][i]) < 1e-3
    # proposals and disagreement pixels are unmeasured, and carry predictions only
    for row in packet["largest_disagreements_unmeasured"] + packet["next_proposals"]["dkgp"] + packet["next_proposals"]["gpr"]:
        assert lookup[tuple(row["xy"])] not in measured and "measured" not in row
    json.dumps(packet)                                       # serializable


def test_proposals_skip_measured_pixels():
    mean, std = np.array([0.5, 0.1, 0.3, 0.2]), np.zeros(4)
    assert lp.proposals(mean, std, 5.0, [1], k=2) == [3, 2]
    assert lp.proposals(mean, np.array([0.0, 0.0, 0.1, 0.0]), 5.0, [], k=1) == [2]     # 0.3 - 5*0.1 is lowest


def test_validate_decision_clips_block_length():
    d = {"driver": "gpr", "block_length": 50, "hypothesis": "h", "expectation": "e"}
    assert lp.validate_decision(d, 40)["block_length"] == lp.BLOCK_MAX
    assert lp.validate_decision({**d, "block_length": 1}, 40)["block_length"] == lp.BLOCK_MIN
    assert lp.validate_decision(d, 3)["block_length"] == 3
    with pytest.raises(ValueError):
        lp.validate_decision({**d, "driver": "other"}, 40)


def test_policies():
    assert lp.POLICIES == ("llm", "dkgp", "gpr")
    for name in ("dkgp", "gpr"):
        planner = lp.make_planner(name)
        assert not planner.uses_llm and planner.decide({})[0]["driver"] == name
    llm = lp.make_planner("llm", model="some-model", think="low")
    assert llm.uses_llm and llm.describe()["model"] == "some-model"
    with pytest.raises(ValueError):
        lp.make_planner("random")
    with pytest.raises(ValueError):
        lp.make_planner("dkgp", model="x")


def test_llm_planner_retries_then_raises(monkeypatch):
    planner = lp.OllamaPlanner(retries=2)
    seeds = []

    def fake_chat(user, attempt=0, human=False):
        seeds.append(planner.seed + attempt)
        return {"message": {"content": "not json"}}

    monkeypatch.setattr(planner, "chat", fake_chat)
    with pytest.raises(RuntimeError) as err:
        planner.decide({"run_state": {"budget_left": 20}})
    assert seeds == [0, 1, 2] and len(err.value.args[1]["attempts"]) == 3


def test_llm_planner_accepts_valid_reply(monkeypatch):
    planner = lp.OllamaPlanner()
    reply = {"driver": "gpr", "block_length": 8, "hypothesis": "h", "expectation": "e"}
    monkeypatch.setattr(planner, "chat", lambda user, attempt=0, human=False: {"message": {"content": json.dumps(reply), "thinking": "t"}})
    decision, meta = planner.decide({"run_state": {"budget_left": 6}})
    assert decision["driver"] == "gpr" and decision["block_length"] == 6 and meta["attempts"][0]["thinking"] == "t"


def test_cli_parser():
    args = build_parser().parse_args(["run", "--policy", "llm", "dkgp", "gpr", "--seeds", "0", "1"])
    assert args.policy == ["llm", "dkgp", "gpr"] and args.seeds == [0, 1] and args.beta == 5.0
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "--policy", "tuned"])


# ----------------------------------------------------------------------------- human channel
def test_human_channel_without_input_is_silent(tmp_path):
    h = lp.HumanChannel(notes_file=tmp_path / "absent.txt")
    h.poll(30)
    section = h.packet_section()
    assert section == {"standing_guidance": None, "notes": [], "questions": []}
    assert h.record()["enabled"] and h.record()["notes"] == []


def test_human_channel_reads_notes_and_answers_from_file(tmp_path):
    f = tmp_path / "seed=000.human.txt"
    h = lp.HumanChannel(standing="prefer gpr near ridges", notes_file=f)
    f.write_text("# comment\nlook at the lower right\nhalf typed line")
    h.poll(30)
    assert [n["note"] for n in h.notes] == ["look at the lower right"] and h.notes[0]["new"]      # incomplete line waits
    h.ask("Is the ridge a different phase?", 30)
    assert h.packet_section()["questions"][0]["status"] == "unanswered"
    with open(f, "a") as fh:
        fh.write("\nAnswer: yes it is\n")
    h.poll(40)
    notes = [n["note"] for n in h.notes]
    assert notes == ["look at the lower right", "half typed line"] and h.notes[0]["new"] is False
    q = h.packet_section()["questions"][0]
    assert q["status"] == "answered" and q["answer"] == "yes it is"
    h.poll(50)                                                    # nothing new: nothing is read twice
    assert len(h.notes) == 2 and h.packet_section()["standing_guidance"] == "prefer gpr near ridges"


def test_human_channel_questions_never_block():
    h = lp.HumanChannel(schedule=[{"at": 45, "note": "scripted note"}, {"at": 70, "answer": "late answer"}])
    h.ask("first question?", 25)
    h.poll(30)
    assert h.notes == []                                          # scheduled note not due yet
    h.ask("second question?", 35)                                 # the first one is closed as unanswered
    assert [q["status"] for q in h.questions] == ["unanswered", "open"]
    h.ask("", 40)                                                 # an empty question changes nothing
    assert len(h.questions) == 2
    h.poll(50)
    assert [n["note"] for n in h.notes] == ["scripted note"]
    h.poll(75)
    assert h.questions[1]["answer"] == "late answer" and h.questions[0]["answer"] is None
    h.poll(80)
    h._add(80, answer="answer with no open question")              # kept visible as a note
    assert h.notes[-1]["note"] == "answer with no open question" and len(h.unused_answers) == 1


def test_prompt_and_schema_unchanged_without_human():
    assert lp.system_prompt(False) == lp.SYSTEM_PROMPT
    assert lp.decision_schema(False) == lp.DECISION_SCHEMA
    assert "question_for_human" in lp.decision_schema(True)["required"]
    assert "question_for_human" not in lp.DECISION_SCHEMA["properties"]            # the base schema is not mutated
    assert lp.system_prompt(True).startswith(lp.SYSTEM_PROMPT) and "may never respond" in lp.system_prompt(True)


class ScriptedPlanner:
    """Stands in for the LLM: records every packet and asks a question at its second decision."""
    uses_llm, name = True, "llm"

    def __init__(self):
        self.packets = []

    def describe(self):
        return {"policy": "llm", "backend": "scripted"}

    def decide(self, packet):
        self.packets.append(packet)
        d = {"driver": ("gpr", "dkgp")[len(self.packets) % 2], "block_length": 5, "hypothesis": "h", "expectation": "e"}
        if len(self.packets) == 2:
            d["question_for_human"] = "Should I favour the ridge?"
        return lp.validate_decision(d, packet["run_state"]["budget_left"]), {"backend": "scripted", "attempts": []}


def fake_fit_predict(problem, selected, seed, epochs=0):
    rng = np.random.default_rng(len(selected))
    n = len(problem["y"])
    return {m: (rng.random(n), rng.random(n) * 0.1) for m in lp.MODELS}


@pytest.fixture
def cheap_fits(monkeypatch):
    import llm_planner.experiment as ex
    monkeypatch.setattr(ex, "fit_predict", fake_fit_predict)


def test_run_without_human_has_no_human_section(cheap_fits):
    planner = ScriptedPlanner()
    out = lp.run_experiment(0, "llm", planner=planner, problem=toy_problem(), n_initial=6, n_acquisitions=20)
    assert len(out["arrays"]["selected_idx"]) == 26 and len(set(out["arrays"]["selected_idx"].tolist())) == 26
    assert all("human" not in p for p in planner.packets)
    assert out["log"]["human"] == {"enabled": False} and out["log"]["system_prompt"] == lp.SYSTEM_PROMPT


def test_run_with_silent_human_completes(cheap_fits, tmp_path):
    planner = ScriptedPlanner()
    human = {"notes_file": tmp_path / "h.txt", "live_file": tmp_path / "live.txt"}       # enabled, but nobody writes
    out = lp.run_experiment(0, "llm", planner=planner, human=human, problem=toy_problem(), n_initial=6, n_acquisitions=20)
    assert sum(b["length"] for b in out["log"]["blocks"]) == 20
    assert all(p["human"]["notes"] == [] and p["human"]["standing_guidance"] is None for p in planner.packets)
    q = out["log"]["human"]["questions"]
    assert len(q) == 1 and q[0]["status"] == "unanswered" and q[0]["answer"] is None      # asked, never answered, run finished
    assert planner.packets[2]["human"]["questions"][0]["status"] == "unanswered"
    assert "OPEN QUESTION" in (tmp_path / "live.txt").read_text() or "No open question" in (tmp_path / "live.txt").read_text()
    assert out["log"]["system_prompt"] == lp.system_prompt(True)


def test_run_delivers_guidance_notes_and_answers(cheap_fits):
    planner = ScriptedPlanner()
    human = {"standing": "the ridges matter", "schedule": [{"at": 11, "note": "try the top"}, {"at": 21, "answer": "yes"}]}
    out = lp.run_experiment(0, "llm", planner=planner, human=human, problem=toy_problem(), n_initial=6, n_acquisitions=20)
    p1, p2, p3 = planner.packets[:3]                               # decisions at 11, 16 and 21 measured pixels
    assert p1["human"]["standing_guidance"] == "the ridges matter"
    assert p1["human"]["notes"] == [{"at_measurement": 11, "note": "try the top", "new": True}]
    assert p2["human"]["notes"][0]["new"] is False and p2["human"]["questions"] == []
    assert p3["human"]["questions"][0]["answer"] == "yes" and p3["human"]["questions"][0]["status"] == "answered"
    rec = out["log"]["human"]
    assert rec["standing_guidance"] == "the ridges matter" and len(rec["notes"]) == 1 and rec["questions"][0]["answer"] == "yes"


def test_fixed_policies_ignore_human(cheap_fits):
    out = lp.run_experiment(0, "gpr", human={"standing": "ignored"}, problem=toy_problem(), n_initial=6, n_acquisitions=12)
    assert out["log"]["human"] == {"enabled": False} and set(out["arrays"]["driver_per_step"].tolist()) == {1}


def test_cli_human_flags():
    args = build_parser().parse_args(["run", "--policy", "llm", "--guidance", "prefer gpr", "--live"])
    assert args.guidance == "prefer gpr" and args.live and args.tag is None
    args = build_parser().parse_args(["note", "--seed", "3", "--answer", "yes"])
    assert args.text == "yes" and args.answer and args.tag == "human"


def test_run_records_defect_region_rmse(cheap_fits):
    out = lp.run_experiment(0, "dkgp", problem=toy_problem(), n_initial=6, n_acquisitions=12)
    a = out["arrays"]
    assert a["rmse_defect_dkgp"].shape == a["rmse_pool_dkgp"].shape == (13,)
    assert a["rmse_defect_gpr"].shape == (13,) and np.all(np.isfinite(a["rmse_defect_gpr"]))


# ----------------------------------------------------------------------------- response maps (targets)
def test_turn_on_voltage_interpolates_first_crossing():
    vdc = np.array([0.0, 1.0, 2.0, 3.0])
    curves = np.array([[0.0, 1.0, 3.0, 9.0],         # crosses 2.0 halfway between 1 V and 2 V
                       [0.0, 0.1, 0.2, 0.3]])        # never reaches 2.0: the top voltage
    assert np.allclose(lp.data.turn_on_voltage(vdc, curves, i_ref=2.0), [1.5, 3.0])


def test_results_are_kept_apart_per_target():
    try:
        base = lp.default_results_dir(12)
    except FileNotFoundError:
        pytest.skip("project data file not found")
    assert lp.default_results_dir(12, "defect") == base
    assert lp.default_results_dir(12, "no_defect").name == "patch12_no_defect"
    assert lp.run_paths("llm", 3, patch_size=12, target="no_defect")[0].parent == base.parent / "patch12_no_defect" / "llm"
    assert lp.run_paths("llm", 3, patch_size=12)[0].parent == base / "llm"


def test_no_defect_map_differs_from_the_defect_map_only_near_the_defect():
    try:
        d, n = lp.load_problem(patch_size=12), lp.load_problem(patch_size=12, target="no_defect")
    except FileNotFoundError:
        pytest.skip("project data file not found")
    assert d["target"] == "defect" and n["target"] == "no_defect"
    assert np.array_equal(d["X"]["dkgp"], n["X"]["dkgp"]) and np.array_equal(d["coords"], n["coords"])
    (cx, cy), far = d["defect_center"], None
    far = np.hypot(d["coords"][:, 1] - cx, d["coords"][:, 0] - cy) > 9
    assert np.allclose(d["y"][far], n["y"][far], atol=1e-3)                       # same response away from the defect
    assert n["y"][d["core_mask"]].mean() > d["y"][d["core_mask"]].mean() + 0.2    # the defect lowers the response
    with pytest.raises(ValueError):
        lp.load_problem(patch_size=12, target="tuned")


def test_run_records_its_target(cheap_fits):
    out = lp.run_experiment(0, "gpr", problem={**toy_problem(), "target": "no_defect"}, n_initial=6, n_acquisitions=6)
    assert out["log"]["target"] == "no_defect" and out["log"]["schema"] == 5
    assert build_parser().parse_args(["run", "--target", "no_defect"]).target == "no_defect"
    assert build_parser().parse_args(["run"]).target == "defect"


# ----------------------------------------------------------------------------- equal-sections statement
def test_equal_sections_adds_one_sentence_and_nothing_else():
    plain, equal = lp.system_prompt(), lp.system_prompt(equal_sections=True)
    assert plain == lp.SYSTEM_PROMPT and lp.EQUAL_SECTIONS_PROMPT not in plain
    assert equal.replace("\n\n" + lp.EQUAL_SECTIONS_PROMPT, "") == plain
    assert equal.index("next_proposals") < equal.index(lp.EQUAL_SECTIONS_PROMPT) < equal.index("Reason from this evidence")
    assert lp.system_prompt(True, True).endswith(lp.HUMAN_PROMPT) and lp.EQUAL_SECTIONS_PROMPT in lp.system_prompt(True, True)


def test_equal_sections_reaches_the_model_and_the_log(monkeypatch, cheap_fits):
    sent = []

    def fake_urlopen(req, timeout=None):
        sent.append(json.loads(req.data))

        class Resp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return json.dumps({"message": {"content": json.dumps(
                {"driver": "gpr", "block_length": 6, "hypothesis": "h", "expectation": "e"})}}).encode()
        return Resp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    out = lp.run_experiment(0, "llm", problem=toy_problem(), n_initial=6, n_acquisitions=12,
                            planner_options={"equal_sections": True})
    assert sent and all(lp.EQUAL_SECTIONS_PROMPT in body["messages"][0]["content"] for body in sent)
    assert out["log"]["system_prompt"] == lp.system_prompt(equal_sections=True)
    assert out["log"]["planner"]["equal_sections"] is True
    assert lp.OllamaPlanner().describe()["equal_sections"] is False


def test_equal_sections_runs_are_stored_apart(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(lp.experiment, "run_experiment", lambda seed, policy, **kw: {"arrays": {"x": np.zeros(1)}, "log": {"patch_size": 12}})
    for options, key in (({"equal_sections": True}, "equal"), ({}, "plain")):
        seen[key] = lp.run_or_load(0, "llm", results_dir=tmp_path, planner_options=options, patch_size=12)
    assert seen["equal"].parent.name == "llm_equal_sections" and seen["plain"].parent.name == "llm"
    assert build_parser().parse_args(["run", "--equal-sections"]).equal_sections is True
