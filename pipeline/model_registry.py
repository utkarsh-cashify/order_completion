import mlflow.pyfunc

class PyfuncWrapper(mlflow.pyfunc.PythonModel):
    """
    Wraps model + preprocessing for MLflow pyfunc
    """

    def __init__(self, preprocessor, handler):
        self.preprocessor = preprocessor
        self.handler = handler

    def predict(self, context, model_input):
        X = self.preprocessor.transform(model_input)
        return self.handler.model.predict_proba(X)[:, 1]
