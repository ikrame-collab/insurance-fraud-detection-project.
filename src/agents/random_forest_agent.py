"""Random Forest agent: fraud probability from the structured claim data.

Model: Random Forest trained on the car insurance claims dataset
(see src/models/train_tabular.py). The decision threshold was chosen by
cross-validation and is saved next to the model.
"""
from __future__ import annotations

import json

from src.agents.base import AgentMessage
from src.agents.common import ROOT, check_model_file, unavailable

_RF: dict = {}


def _load_rf() -> dict:
    if "pipe" not in _RF:
        import joblib

        path = ROOT / "models" / "rf_pipeline.pkl"
        check_model_file(path)
        pipe = joblib.load(path)
        threshold = json.loads((ROOT / "models" / "rf_threshold.json").read_text())["threshold"]
        _RF.update(pipe=pipe, threshold=float(threshold),
                   columns=list(pipe.named_steps["preprocess"].feature_names_in_))
    return _RF


class RandomForestAgent:
    name = "random_forest"

    def run(self, claim) -> AgentMessage:
        features = getattr(claim, "tabular_features", None)
        if not features:
            return unavailable(self.name, "no tabular features supplied")
        try:
            import numpy as np
            import pandas as pd

            rf = _load_rf()
            missing = [c for c in rf["columns"] if c not in features]
            if missing:
                raise ValueError(f"missing features: {missing}")
            data = pd.DataFrame([features], columns=rf["columns"])
            for column in ("DayOfWeekClaimed", "MonthClaimed"):  # same recoding as training
                data[column] = data[column].replace("0", np.nan)
            probability = float(rf["pipe"].predict_proba(data)[0, 1])
        except Exception as exc:
            return unavailable(self.name, f"tabular model unavailable: {type(exc).__name__}: {exc}")

        label = "Fraud" if probability >= rf["threshold"] else "Non-Fraud"
        return AgentMessage(
            self.name, score=round(probability, 4),
            payload={"prediction": label, "threshold": rf["threshold"]},
            explanation=[f"fraud probability {probability:.1%} (threshold {rf['threshold']:.0%})"],
        )
