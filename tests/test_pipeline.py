"""Tests that need no model files and no Ollama.  Run:  python -m pytest -q"""
import json

from src.agents.base import AgentMessage, Blackboard
from src.agents.decision import decide
from src.agents.random_forest_agent import RandomForestAgent
from src.agents.transformer_agent import TransformerAgent
from src.pipeline import Claim, analyze_claim


def board_with(**messages):
    board = Blackboard()
    for msg in messages.values():
        board.write(msg)
    return board


def tab(score, threshold=0.23):
    return AgentMessage("random_forest", score=score, payload={"prediction": "x", "threshold": threshold})


def img(level, name):
    return AgentMessage("cnn", score=0.9, payload={"severity": name, "severity_level": level})


def txt(level, name, flags=()):
    return AgentMessage("transformer", payload={"claimed_severity": name, "claimed_level": level,
                                         "red_flags": list(flags), "summary": ""})


def gone(name):
    return AgentMessage(name, status="unavailable", explanation=["not available"])


# ---- decision rules
def test_high_tabular_probability_means_review():
    assert decide(board_with(t=tab(0.6), i=gone("cnn"), x=gone("transformer")))["decision"] == "REVIEW"


def test_low_probability_and_no_conflict_is_normal():
    assert decide(board_with(t=tab(0.05), i=img(0, "minor"), x=txt(0, "minor")))["decision"] == "NORMAL"


def test_two_level_severity_gap_means_review():
    result = decide(board_with(t=tab(0.05), i=img(0, "minor"), x=txt(2, "severe")))
    assert result["decision"] == "REVIEW" and result["flags"]


def test_one_level_gap_is_only_a_note():
    result = decide(board_with(t=tab(0.05), i=img(0, "minor"), x=txt(1, "moderate")))
    assert result["decision"] == "NORMAL" and result["notes"]


def test_without_tabular_and_no_flags_is_insufficient_evidence():
    result = decide(board_with(t=gone("random_forest"), i=img(1, "moderate"), x=txt(1, "moderate")))
    assert result["decision"] == "INSUFFICIENT_EVIDENCE"


def test_nothing_available_is_insufficient_evidence():
    result = decide(board_with(t=gone("random_forest"), i=gone("cnn"), x=gone("transformer")))
    assert result["decision"] == "INSUFFICIENT_EVIDENCE"
    assert set(result["missing"]) == {"cnn", "transformer", "random_forest"}


def test_llm_red_flags_never_decide_alone():
    result = decide(board_with(t=tab(0.05), i=gone("cnn"), x=txt(1, "moderate", ["vague story"])))
    assert result["decision"] == "NORMAL"
    assert any("vague story" in note for note in result["notes"])


def test_unknown_claimed_severity_does_not_crash():
    assert decide(board_with(t=tab(0.05), i=img(2, "severe"), x=txt(None, "unknown")))["decision"] == "NORMAL"


# ---- transformer agent (fake LLM)
def run_text(reply):
    return TransformerAgent(call=lambda system, user: reply).run(Claim(description="rear bumper dented"))


def test_transformer_agent_accepts_valid_json():
    msg = run_text(json.dumps({"claimed_severity": "Minor", "red_flags": [], "summary": "ok"}))
    assert msg.status == "ok" and msg.payload["claimed_level"] == 0


def test_transformer_agent_rejects_broken_json():
    assert run_text("this is not json").status == "unavailable"


def test_transformer_agent_rejects_invalid_severity():
    assert run_text(json.dumps({"claimed_severity": "catastrophic", "red_flags": []})).status == "unavailable"


def test_transformer_agent_survives_llm_being_down():
    def boom(system, user):
        raise ConnectionError("ollama not running")
    assert TransformerAgent(call=boom).run(Claim(description="x")).status == "unavailable"


def test_transformer_agent_needs_a_description():
    assert TransformerAgent(call=lambda s, u: "{}").run(Claim(description="  ")).status == "unavailable"


# ---- other agents and the pipeline
def test_random_forest_agent_without_features_is_unavailable():
    assert RandomForestAgent().run(Claim()).status == "unavailable"


def test_pipeline_with_fake_agents():
    class Fake:
        def __init__(self, msg): self.msg = msg
        def run(self, claim): return self.msg

    result = analyze_claim(Claim("C1"), agents=[Fake(img(0, "minor")), Fake(txt(2, "severe")), Fake(tab(0.01))])
    assert result["decision"] == "REVIEW" and result["claim_id"] == "C1"
