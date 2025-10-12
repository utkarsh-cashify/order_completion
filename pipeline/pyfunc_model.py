import mlflow.pyfunc
import pandas as pd
import pickle
from .preprocessing import Preprocessor

class OrderCompletionPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        with open(context.artifacts["preprocessor"], "rb") as f:
            obj = pickle.load(f)
        self.preprocessor = Preprocessor(obj["cfg"])
        self.preprocessor.encoders = obj["encoders"]
        self.preprocessor.feature_columns_ = obj["feature_columns_"]

        with open(context.artifacts["model"], "rb") as f:
            self.model = pickle.load(f)

    def predict(self, context, model_input: pd.DataFrame):
        X = self.preprocessor.transform(model_input)
        return self.model.predict_proba(X)[:, 1]
