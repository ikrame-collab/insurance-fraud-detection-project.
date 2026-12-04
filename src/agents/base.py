from dataclasses import dataclass, field


@dataclass
class AgentMessage:
    agent: str
    score: float | None = None
    status: str = "ok"            # "ok" or "unavailable"
    payload: dict = field(default_factory=dict)
    explanation: list[str] = field(default_factory=list)


class Blackboard:
    def __init__(self):
        self._messages: dict[str, AgentMessage] = {}

    def write(self, msg: AgentMessage):
        self._messages[msg.agent] = msg

    def get(self, name: str):
        return self._messages.get(name)

    def missing(self, expected):
        return [n for n in expected
                if n not in self._messages or self._messages[n].status != "ok"]