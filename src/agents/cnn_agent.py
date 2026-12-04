"""CNN agent: assesses the severity of the damage shown in a collision photo.

Model: MobileNetV2 fine-tuned on the vehicle damage severity dataset
(see src/models/train_cnn.py). If anything is missing or fails, the agent
returns an "unavailable" message with the reason.
"""
from __future__ import annotations

from src.agents.base import AgentMessage
from src.agents.common import ROOT, SEVERITY_LEVELS, check_model_file, unavailable

_CNN: dict = {}


def _load_cnn() -> dict:
    if "model" not in _CNN:
        import torch
        from src.models.train_cnn import build_model, make_transforms

        path = ROOT / "models" / "cnn_severity.pt"
        check_model_file(path)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = build_model(len(ckpt["classes"]), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _CNN.update(model=model, classes=ckpt["classes"], transform=make_transforms()[1])
    return _CNN


class CNNAgent:
    name = "cnn"

    def run(self, claim) -> AgentMessage:
        image_path = getattr(claim, "image_path", None)
        if not image_path:
            return unavailable(self.name, "no image supplied for this claim")
        try:
            import torch
            from PIL import Image

            cnn = _load_cnn()
            image = Image.open(image_path).convert("RGB")
            with torch.no_grad():
                logits = cnn["model"](cnn["transform"](image).unsqueeze(0))
            probs = torch.softmax(logits, dim=1)[0].tolist()
        except Exception as exc:
            return unavailable(self.name, f"image model unavailable: {type(exc).__name__}: {exc}")

        names = [c.split("-", 1)[1] for c in cnn["classes"]]  # "01-minor" -> "minor"
        best = max(range(len(probs)), key=probs.__getitem__)
        severity = names[best]
        return AgentMessage(
            self.name, score=round(probs[best], 4),
            payload={"severity": severity, "severity_level": SEVERITY_LEVELS.get(severity),
                     "probabilities": {n: round(p, 4) for n, p in zip(names, probs)}},
            explanation=[f"photo shows {severity} damage (confidence {probs[best]:.0%})"],
        )
