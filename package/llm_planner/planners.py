"""Policies that decide which surrogate drives: the LLM planner, DKGP only, or GPR only."""
from __future__ import annotations

import json
import logging
import time
import urllib.request
from typing import Tuple

from .surrogates import MODELS

logger = logging.getLogger(__name__)

POLICIES = ("llm", "dkgp", "gpr")
POLICY_LABELS = {"llm": "LLM planner", "dkgp": "DKL only", "gpr": "GPR only"}      # display labels; ids stay "dkgp"/"gpr"
BLOCK_MIN, BLOCK_MAX = 5, 10

SYSTEM_PROMPT = """You are the planner of an automated microscopy experiment that maps a scalar response
(a normalized turn-on voltage, between 0 and 1) over a grid of pixels, one measurement at a time.
The experiment is a Bayesian optimization: it looks for the regions where the response is lowest
and wants them mapped accurately within a limited number of measurements.

Two surrogate models are refit on all measurements after every experiment:
- "dkgp": a deep-kernel Gaussian process whose input is the structural-image patch around a pixel.
  It can only be right where the response follows the local image structure.
- "gpr": a Gaussian process whose input is the pixel coordinate (x, y).
  It can only be right where the response varies smoothly in space.
Each pixel has exactly one patch and one coordinate, and both models predict the same response.
One model may predict well in some regions and the other in different regions; in some regions
neither may be reliable.

Exactly one model is the DRIVER. The driver chooses each next pixel as the unmeasured pixel with the
lowest value of (its predicted mean - beta * its predictive sigma). Your job: decide which model drives
the next block of experiments, and for how many experiments (block_length, 5 to 10). Your choice holds
for the whole block; you are called again only when it ends.

You receive a JSON evidence packet:
- run_state: measurements so far, budget left, current driver, lowest response found.
- notebook: your earlier blocks - driver, hypothesis, expectation, and what actually happened.
  Use it to check whether your earlier expectations held, and revise your view if they did not.
- initial_measurements: the randomly placed starting measurements, with location and measured value.
  They were used to fit both models from the start, so they carry no prediction errors.
- error_history: one row per experiment after the initial random ones. Both models predicted each
  measurement BEFORE it was used for fitting, so abs_err_dkgp and abs_err_gpr are honest prediction
  errors at pixel xy = [x, y], whichever model chose that pixel.
- regional_summary: the pool divided into 3 x 3 regions. n_measured counts every measured pixel in the
  region, including the initial random ones; n_with_errors counts only the later experiments, which
  are the ones that have prediction errors. For those it gives each model's mean error and how often
  each was the better predictor. It also gives the lowest response measured in the region and how
  strongly the two models' current predictions disagree over the region's unmeasured pixels.
- largest_disagreements_unmeasured: the unmeasured pixels where the two models' predictions differ most.
- next_proposals: the three pixels each model would choose next if it were the driver.

Reason from this evidence about where each model can be trusted and where the next measurements would
go under each driver.

Reply with one JSON object and nothing else:
{"driver": "dkgp" or "gpr", "block_length": integer from 5 to 10,
 "hypothesis": "<= 60 words: why this driver, naming regions",
 "expectation": "<= 40 words: what you expect to observe during the next block if you are right"}"""

HUMAN_PROMPT = """

A human experimenter may be following the run. The packet then has a "human" section:
- standing_guidance: advice given before the run (may be null).
- notes: remarks the human added during the run, each with the measurement count at which it arrived.
  "new": true marks notes you have not seen before.
- questions: questions you asked earlier, each with the human's answer, or status "unanswered".
Treat human input as advice from someone who knows the sample. Follow it unless the evidence clearly
contradicts it, and state in your hypothesis whether you followed it and, if not, why.
The human may never respond, so never wait for an answer: every decision must stand on the evidence in
this packet. If, and only if, an answer would change your choice, put one short question in
"question_for_human"; otherwise leave it as an empty string.

When the "human" section is present, your reply has a fifth key:
 "question_for_human": "<= 40 words, or an empty string"
"""


#: Optional sentence, placed right after the description of the packet's sections (``equal_sections=True``).
EQUAL_SECTIONS_PROMPT = "The sections of the evidence packet are listed in no particular order, and each section has equal weight."
_AFTER_SECTIONS = "\n\nReason from this evidence about"       # the paragraph that follows the list of sections


def system_prompt(human: bool = False, equal_sections: bool = False) -> str:
    """The instruction text.

    The human section is added only when the human channel is enabled. With ``equal_sections`` the text also
    states that the packet's sections are in no particular order and have equal weight. With both off, the
    text is exactly ``SYSTEM_PROMPT``.
    """
    text = SYSTEM_PROMPT
    if equal_sections:
        if text.count(_AFTER_SECTIONS) != 1:
            raise RuntimeError("cannot place the equal-sections sentence in the instruction text")
        text = text.replace(_AFTER_SECTIONS, "\n\n" + EQUAL_SECTIONS_PROMPT + _AFTER_SECTIONS)
    return text + (HUMAN_PROMPT if human else "")


def decision_schema(human: bool = False) -> dict:
    schema = json.loads(json.dumps(DECISION_SCHEMA))
    if human:
        schema["properties"]["question_for_human"] = {"type": "string"}
        schema["required"].append("question_for_human")
    return schema


DECISION_SCHEMA = {
    "type": "object",
    "properties": {"driver": {"type": "string", "enum": list(MODELS)},
                   "block_length": {"type": "integer", "minimum": BLOCK_MIN, "maximum": BLOCK_MAX},
                   "hypothesis": {"type": "string"}, "expectation": {"type": "string"}},
    "required": ["driver", "block_length", "hypothesis", "expectation"],
}


def validate_decision(d: dict, budget_left: int) -> dict:
    """Check a decision and clip its block length to [BLOCK_MIN, BLOCK_MAX] and to the remaining budget."""
    if d.get("driver") not in MODELS:
        raise ValueError(f"driver must be one of {MODELS}, got {d.get('driver')!r}")
    length = min(max(int(d["block_length"]), BLOCK_MIN), BLOCK_MAX, int(budget_left))
    out = {"driver": d["driver"], "block_length": int(length),
           "hypothesis": str(d.get("hypothesis", ""))[:600], "expectation": str(d.get("expectation", ""))[:400]}
    if d.get("question_for_human"):
        out["question_for_human"] = str(d["question_for_human"]).strip()[:600]
    return out


class FixedPlanner:
    """One model drives every experiment. No LLM is involved."""

    uses_llm = False

    def __init__(self, driver: str):
        if driver not in MODELS:
            raise ValueError(f"driver must be one of {MODELS}")
        self.driver, self.name = driver, driver

    def decide(self, packet: dict) -> Tuple[dict, dict]:
        return ({"driver": self.driver, "block_length": BLOCK_MAX, "hypothesis": f"{self.driver} drives throughout",
                 "expectation": ""}, {"backend": "fixed"})

    def describe(self) -> dict:
        return {"policy": self.name, "backend": "fixed"}


class OllamaPlanner:
    """The LLM planner, served by a local Ollama model."""

    uses_llm = True
    name = "llm"

    def __init__(self, model: str = "gpt-oss:120b", host: str = "http://localhost:11434", think: str = "medium",
                 temperature: float = 0.0, seed: int = 0, num_ctx: int = 32768, timeout: float = 1800.0,
                 retries: int = 2, equal_sections: bool = False):
        self.equal_sections = bool(equal_sections)      # tell the model the packet's sections are unordered and equal
        self.model, self.host, self.think = model, host.rstrip("/"), think
        self.temperature, self.seed, self.num_ctx = temperature, seed, num_ctx
        self.timeout, self.retries = timeout, retries

    def describe(self) -> dict:
        return {"policy": self.name, "backend": "ollama", "model": self.model, "host": self.host, "think": self.think,
                "temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx,
                "equal_sections": self.equal_sections}

    def available_models(self) -> list:
        with urllib.request.urlopen(self.host + "/api/tags", timeout=10) as resp:
            return [m["name"] for m in json.loads(resp.read())["models"]]

    def chat(self, user: str, attempt: int = 0, human: bool = False) -> dict:
        body = {"model": self.model, "stream": False, "format": decision_schema(human), "think": self.think,
                "options": {"temperature": self.temperature, "seed": self.seed + attempt, "num_ctx": self.num_ctx},
                "messages": [{"role": "system", "content": system_prompt(human, self.equal_sections)},
                             {"role": "user", "content": user}]}
        req = urllib.request.Request(self.host + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def decide(self, packet: dict) -> Tuple[dict, dict]:
        """Ask the model for the next block. Returns (decision, meta); raises if every attempt is invalid."""
        user = "Evidence packet:\n" + json.dumps(packet, separators=(",", ":"))
        meta = {"backend": "ollama", "model": self.model, "think": self.think, "attempts": []}
        for attempt in range(self.retries + 1):
            t0 = time.time()
            rec: dict = {}                                 # one entry per attempt, valid or not
            try:
                out = self.chat(user, attempt, human="human" in packet)   # a retry uses a different sampling seed
                msg = out.get("message", {})
                rec.update(raw=msg.get("content", ""), thinking=msg.get("thinking", ""),
                           prompt_tokens=out.get("prompt_eval_count"), output_tokens=out.get("eval_count"))
                decision = validate_decision(json.loads(msg["content"]), packet["run_state"]["budget_left"])
                rec["seconds"] = round(time.time() - t0, 2)
                meta["attempts"].append(rec)
                return decision, meta
            except Exception as exc:
                rec.update(seconds=round(time.time() - t0, 2), error=repr(exc))
                meta["attempts"].append(rec)
                logger.warning("planner attempt %d failed: %r", attempt + 1, exc)
        raise RuntimeError("the planner gave no valid decision", meta)


def make_planner(policy: str, **options):
    """``"llm"`` -> OllamaPlanner(**options); ``"dkgp"`` / ``"gpr"`` -> that model drives throughout."""
    if policy == "llm":
        return OllamaPlanner(**options)
    if policy in MODELS:
        if options:
            raise ValueError(f"policy {policy!r} takes no planner options")
        return FixedPlanner(policy)
    raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
