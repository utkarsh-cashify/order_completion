import os, pickle
import mlflow
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from .preprocessing import Preprocessor
from .utils import get_model_handler
from .pyfunc_model import OrderCompletionPyfunc
import optuna


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
        mlflow.set_experiment("order_completion_notebook_mirror")

    # --------------------------
    # model-aware Optuna search
    # --------------------------
    def _objective(self, trial, X, y, HandlerClass):
        model_type = self.cfg["model_name"]
        metric = self.cfg.get("optimize_for", "auc")

        # 🔸 different search spaces per model
        if model_type == "xgboost":
            params = {
                "max_depth": trial.suggest_int("max_depth", 6, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 6),
                "gamma": trial.suggest_float("gamma", 0.0, 0.4)
            }
        elif model_type == "random_forest":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 6, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None])
            }
        elif model_type == "lightgbm":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 800),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2),
                "num_leaves": trial.suggest_int("num_leaves", 20, 80),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0)
            }
        else:
            raise ValueError(f"Unsupported model type for Optuna: {model_type}")

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.cfg["random_state"])
        scores = []

        for tr_idx, va_idx in skf.split(X, y):
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
            model = HandlerClass(params)
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_va)
            y_prob = model.predict_proba(X_va)[:, 1]

            if metric == "accuracy":
                s = accuracy_score(y_va, y_pred)
            elif metric == "loss":
                s = 1 - accuracy_score(y_va, y_pred)
            else:
                s = roc_auc_score(y_va, y_prob)
            scores.append(s)
        return float(np.mean(scores))

    # --------------------------
    # main training run
    # --------------------------
    def run(self):
        df = pd.read_csv(self.cfg["csv_path"])
        target = self.cfg["target"]

        preproc = Preprocessor(self.cfg)
        X, y = preproc.fit_transform(df, target)
        HandlerClass = get_model_handler(self.cfg["model_name"])

        params = {}
        if self.cfg.get("use_optuna", False):
            n_trials = self.cfg.get("n_trials", 15)
            print(f"⚙️  Running Optuna for {n_trials} trials on {self.cfg['model_name']}...")
            study = optuna.create_study(direction="maximize")
            study.optimize(lambda t: self._objective(t, X, y, HandlerClass),
                           n_trials=n_trials, show_progress_bar=True)
            params = study.best_params
            print("✅ Best hyperparameters found by Optuna:", params)
        else:
            print("⚙️  Skipping Optuna — using default model parameters.")

        # train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.cfg["test_size"],
            random_state=self.cfg["random_state"], stratify=y
        )

        handler = HandlerClass(params)
        handler.fit(X_train, y_train)

        # evaluate
        y_tr_pred = handler.predict(X_train)
        y_tr_prob = handler.predict_proba(X_train)[:, 1]
        y_te_pred = handler.predict(X_test)
        y_te_prob = handler.predict_proba(X_test)[:, 1]

        train_acc = accuracy_score(y_train, y_tr_pred)
        test_acc  = accuracy_score(y_test, y_te_pred)
        train_auc = roc_auc_score(y_train, y_tr_prob)
        test_auc  = roc_auc_score(y_test, y_te_prob)

        print("\n📊 TRAIN REPORT")
        print(classification_report(y_train, y_tr_pred))
        print("\n📊 TEST REPORT")
        print(classification_report(y_test, y_te_pred))
        print(f"\n✅ Acc(train/test): {train_acc:.4f} / {test_acc:.4f} | AUC(train/test): {train_auc:.4f} / {test_auc:.4f}")

        # confusion matrix
        cm = confusion_matrix(y_test, y_te_pred)
        os.makedirs("artifacts", exist_ok=True)
        cm_path = "artifacts/confusion_matrix.png"
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title("Confusion Matrix (Test)")
        plt.xlabel("Predicted"); plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(cm_path); plt.close()

        # save locally
        local_model_path = f"{self.cfg['model_name']}_final_model.pkl"
        with open(local_model_path, "wb") as f:
            pickle.dump(handler.model, f)
        preproc_path = "artifacts/preprocessor.pkl"
        preproc.save(preproc_path)
        print(f"💾 Saved locally: {local_model_path} and {preproc_path}")

        # log to MLflow
        with mlflow.start_run(run_name=f"{self.cfg['model_name']}_run"):
            mlflow.log_params(params)
            mlflow.log_metrics({
                "train_accuracy": train_acc,
                "test_accuracy": test_acc,
                "train_auc": train_auc,
                "test_auc": test_auc
            })
            mlflow.log_artifact(cm_path, artifact_path="plots")
            mlflow.log_artifact(local_model_path, artifact_path="native")
            mlflow.log_artifact(preproc_path, artifact_path="preprocessing")

            artifacts = {"preprocessor": preproc_path, "model": local_model_path}
            mlflow.pyfunc.log_model(
                name=f"order-completion-{self.cfg['model_name']}",
                python_model=OrderCompletionPyfunc(),
                artifacts=artifacts
            )

        print("✅ Logged to MLflow (metrics + confusion matrix + pyfunc).")
