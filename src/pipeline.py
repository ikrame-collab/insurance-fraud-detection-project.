"""Run the three agents on a claim and apply the decision rules."""
from __future__ import annotations

from dataclasses import dataclass

from src.agents.base import Blackboard
from src.agents.decision import decide
from src.agents.cnn_agent import CNNAgent
from src.agents.random_forest_agent import RandomForestAgent
from src.agents.transformer_agent import TransformerAgent


@dataclass
class Claim:
    claim_id: str | None = None
    description: str | None = None
    image_path: str | None = None
    tabular_features: dict | None = None


def analyze_claim(claim: Claim, agents=None) -> dict:
    board = Blackboard()
    for agent in agents or (CNNAgent(), TransformerAgent(), RandomForestAgent()):
        board.write(agent.run(claim))
    return decide(board, claim.claim_id)
