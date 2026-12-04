"""Helpers shared by the three agents."""
from __future__ import annotations

from pathlib import Path

from src.agents.base import AgentMessage

ROOT = Path(__file__).resolve().parents[2]
SEVERITY_LEVELS = {"minor": 0, "moderate": 1, "severe": 2}


def unavailable(agent: str, why: str) -> AgentMessage:
    """Message returned when an agent cannot run. Never invent a result."""
    return AgentMessage(agent, status="unavailable", explanation=[why])


def check_model_file(path: Path) -> None:
    """Fail with a clear message if the file is missing or is a Git LFS stub."""
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found")
    if path.stat().st_size < 1000:
        raise RuntimeError(f"{path.name} is a Git LFS pointer, not the real model: run 'git lfs pull'")
