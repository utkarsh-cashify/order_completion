from abc import ABC, abstractmethod

class BaseModelHandler(ABC):
    def __init__(self, params=None):
        self.params = params or {}
        self.model = None

    @abstractmethod
    def build_model(self):
        pass

    def fit(self, X, y):
        if self.model is None:
            self.model = self.build_model()
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)
