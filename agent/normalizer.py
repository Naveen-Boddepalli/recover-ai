"""Failure normalization: messy multi-gateway error strings -> canonical enum.

Two layers, in this order (plan.md §2.2):

1. **Deterministic dictionary.** `taxonomy/code_map.yaml`, keyed on
   `(psp, rail, code)`. Instant, auditable, and it carries ~90% of volume.
2. **LLM fallback.** Only for codes the dictionary has never seen. Constrained
   to the canonical enum with a confidence score; below threshold the result is
   discarded. Wired in Phase 7 — the interface is here so the dictionary path
   never has to change shape.

Anything unresolved becomes `UNKNOWN`, which is **not** the same thing as a
hard decline. A hard decline is "the network forbids a retry"; UNKNOWN is "we
do not know why this failed". They get separate gate rules (`G-HARD` vs
`G-UNKNOWN`) so the safety tax is attributable to the right cause, and so
"how much is the unknown bucket costing us?" is a number rather than a shrug.

SECURITY: `psp_message` is untrusted input from an external system. It is
passed to the LLM as data inside a delimited block, never as instruction, and
the dictionary path never interprets it at all (plan.md §10).
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import yaml

from taxonomy.canonical import HARD_DECLINE_CLASSES, ClassSource, FailureClass, Rail

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAP_PATH = REPO_ROOT / "taxonomy" / "code_map.yaml"


@dataclass(frozen=True, slots=True)
class Classification:
    canonical_class: FailureClass
    hard_decline: bool
    source: ClassSource
    confidence: float
    evidence: str | None = None
    model_version: str = "dict-0.1.0"

    @property
    def is_unknown(self) -> bool:
        return self.canonical_class is FailureClass.UNKNOWN


#: What we fall back to when nothing resolves. Conservative by construction:
#: the class is UNKNOWN and the gate refuses to re-present the instrument.
#: Deliberately NOT flagged hard_decline — see the module docstring.
UNKNOWN_CLASSIFICATION = Classification(
    canonical_class=FailureClass.UNKNOWN,
    hard_decline=False,
    source=ClassSource.DEFAULT,
    confidence=0.0,
    evidence="no dictionary entry; LLM fallback unavailable or low-confidence",
    model_version="default-0.1.0",
)


class LLMClassifier(Protocol):
    """Phase 7 seam. Returns None when it cannot answer confidently."""

    def classify(self, psp: str, rail: str, code: str, message: str) -> Classification | None: ...


class Normalizer:
    def __init__(
        self,
        code_map_path: str | Path = DEFAULT_MAP_PATH,
        llm: LLMClassifier | None = None,
        confidence_threshold: float = 0.70,
    ) -> None:
        raw = yaml.safe_load(Path(code_map_path).read_text())
        self.version: str = str(raw.get("version", "0"))
        self.verified_against = raw.get("verified_against")
        self._llm = llm
        self._threshold = float(confidence_threshold)

        self._table: dict[tuple[str, str, str], Classification] = {}
        for e in raw["entries"]:
            cls = FailureClass(e["canonical_class"])
            entry = Classification(
                canonical_class=cls,
                hard_decline=bool(e["hard_decline"]),
                source=ClassSource.DICTIONARY,
                confidence=float(e["confidence"]),
                evidence=e.get("note"),
                model_version=f"dict-{self.version}",
            )
            self._table[(str(e["psp"]), str(e["rail"]), str(e["code"]))] = entry

        # Promotion-loop telemetry (plan.md §2.2): which unmapped codes keep
        # showing up, so the dictionary can grow where it actually pays.
        self.stats: collections.Counter[str] = collections.Counter()
        self.misses: collections.Counter[tuple[str, str, str]] = collections.Counter()

    # -- lookup ------------------------------------------------------------

    def _dictionary_lookup(self, psp: str, rail: str, code: str) -> Classification | None:
        for key in (
            (psp, rail, code),
            ("*", rail, code),
            (psp, rail, code.upper()),
            ("*", rail, code.upper()),
        ):
            hit = self._table.get(key)
            if hit is not None:
                return hit
        return None

    def classify(
        self, psp: str, rail: str | Rail, code: str | None, message: str | None = None
    ) -> Classification:
        self.stats["total"] += 1
        rail_s = rail.value if isinstance(rail, Rail) else str(rail)
        code_s = (code or "").strip()
        msg_s = (message or "").strip()

        if code_s:
            hit = self._dictionary_lookup(psp, rail_s, code_s)
            if hit is not None:
                self.stats["dictionary"] += 1
                return hit

        self.misses[(psp, rail_s, code_s)] += 1

        if self._llm is not None:
            guess = self._llm.classify(psp, rail_s, code_s, msg_s)
            if guess is not None and guess.confidence >= self._threshold:
                self.stats["llm"] += 1
                # An LLM may not invent a hard/soft flag out of line with the
                # class it chose: the class-level default wins on disagreement.
                hard = guess.hard_decline or guess.canonical_class in HARD_DECLINE_CLASSES
                return Classification(
                    canonical_class=guess.canonical_class,
                    hard_decline=hard,
                    source=ClassSource.LLM,
                    confidence=guess.confidence,
                    evidence=guess.evidence,
                    model_version=guess.model_version,
                )
            self.stats["llm_low_confidence"] += 1

        self.stats["unknown"] += 1
        return UNKNOWN_CLASSIFICATION

    # -- reporting ---------------------------------------------------------

    def coverage(self) -> dict[str, float | int]:
        total = max(1, self.stats["total"])
        return {
            "total": self.stats["total"],
            "dictionary": self.stats["dictionary"],
            "llm": self.stats["llm"],
            "unknown": self.stats["unknown"],
            "dictionary_coverage": self.stats["dictionary"] / total,
            "llm_fallback_rate": self.stats["llm"] / total,
            "unknown_rate": self.stats["unknown"] / total,
        }

    def promotion_candidates(self, top: int = 15) -> list[tuple[tuple[str, str, str], int]]:
        """Unmapped (psp, rail, code) triples ranked by how much volume they
        carry — the queue for growing `code_map.yaml` where it pays."""
        return self.misses.most_common(top)


def persist_classification(conn, attempt_id: str, c: Classification) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO failure_classifications "
        "(attempt_id, canonical_class, hard_decline, source, confidence, evidence, "
        "model_version) VALUES (?,?,?,?,?,?,?)",
        (
            attempt_id,
            c.canonical_class.value,
            int(c.hard_decline),
            c.source.value,
            c.confidence,
            c.evidence,
            c.model_version,
        ),
    )
