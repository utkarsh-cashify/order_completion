from lightgbm import LGBMClassifier
from ..base_model import BaseModelHandler

class LightGBMHandler(BaseModelHandler):
    def build_model(self):
        defaults = dict(
            n_estimators=700,
            learning_rate=0.08,
            subsample=0.7,
            colsample_bytree=0.7,
            random_state=42
        )
        return LGBMClassifier(**{**defaults, **self.params})
