from sklearn.ensemble import RandomForestClassifier
from ..base_model import BaseModelHandler

class RandomForestHandler(BaseModelHandler):
    def build_model(self):
        defaults = dict(
            n_estimators=300,
            max_depth=12,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
        return RandomForestClassifier(**{**defaults, **self.params})
