"""Engineering knowledge the agent can search: design guidelines and past designer decisions.

Two sources, both plain files so designers can read and edit them:

- ``knowledge/*.md``: guideline notes, one entry per ``## `` section;
- a proposal log (proposals.py format): every past proposal with the designer's decision and
  note. A rejection note such as "keep OSR <= 256 for the codec line" is exactly the kind of
  knowledge that never makes it into a spec sheet.

Search is BM25 over words; small corpora do not need embeddings, and every hit is cited by id.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from adcagent.proposals import ProposalStore

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = {"the", "a", "an", "and", "or", "of", "for", "to", "in", "on", "is", "it", "with", "by", "at", "be",
         "this", "that", "our", "we", "as", "from", "are", "was", "not", "no"}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Doc:
    id: str
    kind: str  # guideline | decision
    title: str
    text: str


class KnowledgeBase:
    def __init__(self, docs: list[Doc]):
        self.docs = docs
        self._tokens = [tokenize(d.title + " " + d.text) for d in docs]
        self._df = Counter(t for toks in self._tokens for t in set(toks))
        self._avgdl = sum(map(len, self._tokens)) / max(1, len(self._tokens))

    @classmethod
    def load(cls, notes_dir: Path | str | None = None, runs_dir: Path | str | None = None) -> KnowledgeBase:
        docs: list[Doc] = []
        if notes_dir and Path(notes_dir).exists():
            for path in sorted(Path(notes_dir).glob("*.md")):
                for i, section in enumerate(re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]):
                    title, _, body = section.partition("\n")
                    docs.append(Doc(f"{path.stem}#{i + 1}", "guideline", title.strip(), body.strip()))
        if runs_dir:
            for p in ProposalStore(runs_dir).list():
                prop = p["proposal"]
                d = p.get("decision") or {}
                text = (f"Request: {p['prompt']}\nArchitecture {prop['architecture']}, design {prop['design']}, "
                        f"metrics {prop.get('metrics')}.\nSummary: {prop.get('summary', '')}\n"
                        f"Decision: {p['status']}" + (f" by {d.get('by')}: {d.get('note')}" if d else ""))
                docs.append(Doc(p["id"], "decision", f"{p['status']}: {p['prompt'][:80]}", text))
        return cls(docs)

    def search(self, query: str, k: int = 5, k1: float = 1.5, b: float = 0.75) -> list[dict]:
        q = tokenize(query)
        n = len(self.docs)
        scored = []
        for doc, toks in zip(self.docs, self._tokens, strict=True):
            tf = Counter(toks)
            score = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                score += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(toks) / self._avgdl))
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda x: -x[0])
        return [{"id": d.id, "kind": d.kind, "title": d.title, "text": d.text[:900], "score": round(s, 2)}
                for s, d in scored[:k]]
