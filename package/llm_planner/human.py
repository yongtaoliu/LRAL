"""Optional, non-blocking human input for a planner run.

Three channels, all optional:

  standing guidance   text given before the run, shown to the planner at every decision
  live notes          remarks added during the run; picked up at the next block boundary
  planner questions   the planner may ask one short question; an answer, if it comes, is shown
                      at the next boundary, otherwise the question is shown as unanswered

The run never waits for a person. At each block boundary ``poll`` collects whatever has arrived and
the run continues. With no input at all, the planner simply decides from the evidence.

Live input comes from a plain text file that the human appends to while the run is going
(one line per item):

    the lower-right ridge looks like a different phase        <- a note
    answer: yes, keep exploring there                          <- answers the open question
    # lines starting with # are ignored

or from a schedule (for repeatable tests): ``[{"at": 45, "note": "..."}, {"at": 60, "answer": "..."}]``,
where ``at`` is the number of measured pixels at or after which the item is delivered.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

ANSWER_PREFIXES = ("answer:", "a:")
MAX_TEXT = 600


class HumanChannel:
    def __init__(self, standing: Optional[str] = None, notes_file: Optional[Path] = None,
                 schedule: Optional[List[dict]] = None, live_file: Optional[Path] = None):
        self.standing = (standing or "").strip()[:4000] or None
        self.notes_file = Path(notes_file) if notes_file else None
        self.live_file = Path(live_file) if live_file else None
        self.schedule = sorted((dict(item) for item in (schedule or [])), key=lambda item: item["at"])
        self.notes: List[dict] = []          # {"at_measurement", "note", "new"}
        self.questions: List[dict] = []      # {"asked_at_measurement", "question", "answer", "status"}
        self.unused_answers: List[dict] = []
        self._offset = 0                     # bytes of notes_file already consumed
        self._sched_i = 0

    # ------------------------------------------------------------------ incoming
    def _read_new_lines(self) -> List[str]:
        if not self.notes_file or not self.notes_file.is_file():
            return []
        with open(self.notes_file, "rb") as fh:
            fh.seek(self._offset)
            chunk = fh.read()
        end = chunk.rfind(b"\n")             # only complete lines; a line still being typed waits
        if end < 0:
            return []
        self._offset += end + 1
        return chunk[:end].decode("utf-8", errors="replace").splitlines()

    def _add(self, n_measured: int, note: Optional[str] = None, answer: Optional[str] = None) -> None:
        if answer is not None:
            answer = answer.strip()[:MAX_TEXT]
            open_q = self.open_question()
            if answer and open_q is not None:
                open_q.update(answer=answer, status="answered", answered_at_measurement=int(n_measured), new=True)
            elif answer:                     # nothing to answer: keep it visible as a note
                self.unused_answers.append({"at_measurement": int(n_measured), "answer": answer})
                self.notes.append({"at_measurement": int(n_measured), "note": answer, "new": True})
        if note is not None and note.strip():
            self.notes.append({"at_measurement": int(n_measured), "note": note.strip()[:MAX_TEXT], "new": True})

    def poll(self, n_measured: int) -> None:
        """Collect everything that has arrived by now. Never blocks."""
        for item in self.notes:
            item["new"] = False
        for q in self.questions:
            q["new"] = False
        while self._sched_i < len(self.schedule) and self.schedule[self._sched_i]["at"] <= n_measured:
            item = self.schedule[self._sched_i]
            self._add(n_measured, note=item.get("note"), answer=item.get("answer"))
            self._sched_i += 1
        for line in self._read_new_lines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            low = line.lower()
            prefix = next((p for p in ANSWER_PREFIXES if low.startswith(p)), None)
            if prefix:
                self._add(n_measured, answer=line[len(prefix):])
            else:
                self._add(n_measured, note=line)

    # ------------------------------------------------------------------ questions
    def open_question(self) -> Optional[dict]:
        return self.questions[-1] if self.questions and self.questions[-1]["status"] == "open" else None

    def ask(self, question: Optional[str], n_measured: int) -> None:
        """Register the planner's question. An earlier unanswered question is closed as unanswered."""
        question = (question or "").strip()[:MAX_TEXT]
        if not question:
            return
        open_q = self.open_question()
        if open_q is not None:
            open_q["status"] = "unanswered"
        self.questions.append({"asked_at_measurement": int(n_measured), "question": question, "answer": None,
                               "status": "open"})

    # ------------------------------------------------------------------ outgoing
    def packet_section(self) -> dict:
        """What the planner is shown. An open question is reported as unanswered (so far)."""
        return {"standing_guidance": self.standing,
                "notes": [dict(n) for n in self.notes],
                "questions": [{"asked_at_measurement": q["asked_at_measurement"], "question": q["question"],
                               "answer": q["answer"], "status": "answered" if q["status"] == "answered" else "unanswered"}
                              for q in self.questions]}

    def write_live(self, text: str) -> None:
        """Update the status file a human can watch during the run."""
        if not self.live_file:
            return
        self.live_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.live_file.with_suffix(self.live_file.suffix + ".tmp")
        tmp.write_text(text)
        tmp.replace(self.live_file)

    def record(self) -> dict:
        """Everything that was provided and asked, for the run log."""
        if self.open_question() is not None:
            self.open_question()["status"] = "unanswered"
        strip = lambda items: [{k: v for k, v in item.items() if k != "new"} for item in items]
        return {"enabled": True, "standing_guidance": self.standing, "notes": strip(self.notes),
                "questions": strip(self.questions), "notes_file": str(self.notes_file) if self.notes_file else None,
                "schedule": self.schedule, "unused_answers": self.unused_answers}


def make_human(spec) -> Optional[HumanChannel]:
    """None -> no human channel. A HumanChannel is returned as is. A dict gives its constructor arguments."""
    if spec is None or isinstance(spec, HumanChannel):
        return spec
    return HumanChannel(**spec)
