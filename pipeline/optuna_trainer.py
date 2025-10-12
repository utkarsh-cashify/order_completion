import os
import optuna
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from .utils import load_class
from .preprocessing import Preprocessor
from .model_registry import PyfuncWrapper

class OptunaCVTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        uri = os.path.expandvars(cfg["mlflow"]["tracking_uri"])
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    def _evaluate_fold(self, X, y, params, HandlerClass, metric, n_splits=5):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.cfg["data"]["random_state"])
        scores = []

        for train_idx, val_idx in skf.split(X, y):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = HandlerClass(params)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            y_prob = model.predict_proba(X_val)[:, 1]

            if metric == "accuracy":
                score = accuracy_score(y_val, y_pred)
            elif metric == "auc":
                score = roc_auc_score(y_val, y_prob)
            elif metric == "loss":
                score = 1 - accuracy_score(y_val, y_pred)
            else:
                raise ValueError("Invalid metric")

            scores.append(score)
        return np.mean(scores)

    def _objective(self, trial, X, y, HandlerClass):
        param_space = self.cfg["model_handler"]["param_space"]
        base_params = self.cfg["model_handler"].get("base_params", {})
        metric = self.cfg["optuna"]["optimize_for"]
        n_folds = self.cfg["optuna"].get("cv_folds", 5)

        sampled_params = {}
        for k, v in param_space.items():
            if isinstance(v[0], float):
                sampled_params[k] = trial.suggest_float(k, v[0], v[1])
            else:
                sampled_params[k] = trial.suggest_int(k, v[0], v[1])

        params = {**base_params, **sampled_params}
        score = self._evaluate_fold(X, y, params, HandlerClass, metric, n_splits=n_folds)
        return score if metric != "loss" else -score

    def run(self):
        df = pd.read_csv(self.cfg["data"]["csv_path"])
        target = self.cfg["data"]["target"]

        preproc = Preprocessor(self.cfg)
        X, y = preproc.fit_transform(df, target)

        HandlerClass = load_class(self.cfg["model_handler"]["module"], self.cfg["model_handler"]["class_name"])

        # === Optuna search ===
        if self.cfg["optuna"]["enable"]:
            study = optuna.create_study(direction="maximize")
            study.optimize(lambda trial: self._objective(trial, X, y, HandlerClass),
                           n_trials=self.cfg["optuna"]["n_trials"],
                           show_progress_bar=True)
            best_params = {**self.cfg["model_handler"]["base_params"], **study.best_params}
            print("✅ Best Params:", best_params)
        else:
            best_params = self.cfg["model_handler"]["base_params"]

        # === Final training on full dataset ===
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.cfg["data"]["test_size"],
            random_state=self.cfg["data"]["random_state"],
            stratify=y
        )

        handler = HandlerClass(best_params)
        handler.fit(X_train, y_train)

        y_pred = handler.predict(X_test)
        y_prob = handler.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        with mlflow.start_run(run_name=self.cfg["run_name"]):
            mlflow.log_params(best_params)
            mlflow.log_metrics({"accuracy": acc, "roc_auc": auc})
            pyfunc_model = PyfuncWrapper(preproc, handler)
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=pyfunc_model,
                registered_model_name=self.cfg["mlflow"]["registered_model_name"]
            )
        print(f"✅ Final model logged — Accuracy: {acc:.4f}, AUC: {auc:.4f}")
