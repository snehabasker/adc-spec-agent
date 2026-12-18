"""Append-only proposal and decision log: the agent proposes, a designer decides.

Two JSONL files under ``runs/``: proposals (with the full tool trace that produced them)
and decisions. Nothing is ever rewritten; a proposal's status is derived from the latest
decision about it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

DECISIONS = ("approve", "reject")
STATUS = {"approve": "approved", "reject": "rejected"}


class ProposalStore:
    def __init__(self, root: Path | str = "runs"):
        self.root = Path(root)
        self.proposals_path = self.root / "proposals.jsonl"
        self.decisions_path = self.root / "decisions.jsonl"

    def _append(self, path: Path, record: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    @staticmethod
    def _read(path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def record_run(self, run_id: str, prompt: str, result: dict) -> list[str]:
        """Store each proposal of an agent run under a globally unique id; return the ids."""
        ids = []
        for p in result["proposals"]:
            pid = f"{run_id}/{p['proposal_id']}"
            self._append(self.proposals_path, {
                "id": pid, "created": time.time(), "prompt": prompt, "proposal": p,
                "model": result.get("model"), "prompt_version": result.get("prompt_version"),
                "trace": result.get("trace", []),
            })
            ids.append(pid)
        return ids

    def decide(self, proposal_id: str, decision: str, by: str, note: str = "") -> dict:
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}")
        if not by.strip():
            raise ValueError("a decision needs the name of the person making it")
        if proposal_id not in {p["id"] for p in self._read(self.proposals_path)}:
            raise KeyError(f"unknown proposal {proposal_id!r}")
        record = {"id": proposal_id, "decision": decision, "by": by, "note": note, "at": time.time()}
        self._append(self.decisions_path, record)
        return record

    def list(self) -> list[dict]:
        latest = {}
        for d in self._read(self.decisions_path):
            latest[d["id"]] = d
        out = []
        for p in self._read(self.proposals_path):
            d = latest.get(p["id"])
            out.append({**p, "status": STATUS[d["decision"]] if d else "pending_approval", "decision": d})
        return out
