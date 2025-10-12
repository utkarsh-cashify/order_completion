from xgboost import XGBClassifier
from ..base_model import BaseModelHandler

class XGBoostHandler(BaseModelHandler):
    def build_model(self):
        # defaults chosen to match your notebook’s generalization behaviour
        defaults = dict(
            n_estimators=700,
            learning_rate=0.08,   # eta
            max_depth=10,
            subsample=0.7,
            colsample_bytree=0.7,
            min_child_weight=3,
            gamma=0.2,
            reg_lambda=1.2,
            reg_alpha=1.7,
            eval_metric="auc",
            tree_method="hist",
            random_state=42
        )
        return XGBClassifier(**{**defaults, **self.params})
