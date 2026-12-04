"""Rule-based decision layer. No LLM here: same input, same decision, always.

The rules are design choices, not a trained model. No dataset links claim
text, photo and policy data, so the combined decision has no measured accuracy.
"""
from __future__ import annotations

from src.agents.base import Blackboard

EXPECTED = ("cnn", "transformer", "random_forest")
# None = use the threshold saved with the Random Forest.
RF_THRESHOLD_OVERRIDE: float | None = None
# Photo vs report severity must differ by this many levels to be flagged.
# 1 level is not flagged: the CNN confuses neighbouring levels about 30% of the time.
SEVERITY_GAP_FLAG = 2


def _evidence(msg) -> dict:
    if msg is None:
        return {"status": "not_run"}
    return {"status": msg.status, "score": msg.score,
            "payload": dict(msg.payload), "explanation": list(msg.explanation)}


def decide(board: Blackboard, claim_id: str | None = None) -> dict:
    cnn, transformer, forest = (board.get(n) for n in EXPECTED)
    ok = lambda m: m is not None and m.status == "ok"  # noqa: E731
    flags: list[str] = []
    notes: list[str] = []

    # Rule 1: the Random Forest is the only model trained on real fraud labels.
    if ok(forest):
        threshold = RF_THRESHOLD_OVERRIDE or forest.payload["threshold"]
        if forest.score >= threshold:
            flags.append(f"tabular fraud probability {forest.score:.1%} reaches the threshold {threshold:.0%}")
    else:
        notes.append("random forest unavailable: " + (forest.explanation[0] if forest else "not run"))

    # Rule 2: the CNN (photo) and the transformer (report) must roughly agree on how severe the damage is.
    if ok(cnn) and ok(transformer):
        photo, claimed = cnn.payload["severity_level"], transformer.payload["claimed_level"]
        if photo is not None and claimed is not None:
            gap = abs(photo - claimed)
            if gap >= SEVERITY_GAP_FLAG:
                flags.append(f"report claims {transformer.payload['claimed_severity']} damage but the photo shows "
                             f"{cnn.payload['severity']}")
            elif gap == 1:
                notes.append("photo and report differ by one severity level (within the CNN's usual error)")
    for label, msg in (("image", cnn), ("text", transformer)):
        if not ok(msg):
            notes.append(f"{label} not checked: " + (msg.explanation[0] if msg else "not run"))

    # Rule 3: red flags written by the LLM are shown to the reviewer, never used
    # to decide (small local models can invent them).
    if ok(transformer) and transformer.payload["red_flags"]:
        notes.append("text red flags (for the reviewer): " + "; ".join(transformer.payload["red_flags"]))

    if flags:
        decision = "REVIEW"
    elif ok(forest):
        decision = "NORMAL"
    else:
        decision = "INSUFFICIENT_EVIDENCE"

    return {
        "claim_id": claim_id,
        "decision": decision,
        "flags": flags,
        "notes": notes,
        "missing": board.missing(EXPECTED),
        "evidence": {"cnn": _evidence(cnn), "transformer": _evidence(transformer),
                     "random_forest": _evidence(forest)},
        "policy": "rule-based decision; combined performance not measured",
    }
