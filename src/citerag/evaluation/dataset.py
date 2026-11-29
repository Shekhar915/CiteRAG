import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GoldenItem:
    """A question and the passage that must be retrieved to answer it."""

    question: str
    source: str
    evidence: str  # text that must appear in a retrieved chunk of `source`


def load_golden(path: Path) -> list[GoldenItem]:
    """Read a JSONL golden set; blank lines are skipped, bad lines raise ValueError."""
    items: list[GoldenItem] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            items.append(GoldenItem(data["question"], data["source"], data["evidence"]))
        except (json.JSONDecodeError, KeyError) as exc:
            raise ValueError(f"{path.name} line {number}: invalid golden item ({exc})") from exc
    return items
