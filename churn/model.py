import logging

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from churn.features import build_features

log = logging.getLogger("churn.model")


class ChurnModel:
    def __init__(self) -> None:
        self.classifier = GradientBoostingClassifier(random_state=42)
        self.auc: float | None = None

    def train(self, customers: pd.DataFrame) -> None:
        log.info("Building features")
        features = build_features(customers)
        x_train, x_test, y_train, y_test = train_test_split(
            features, customers["churned"], test_size=0.2, random_state=42, stratify=customers["churned"]
        )
        log.info("Training on %d customers", len(x_train))
        self.classifier.fit(x_train, y_train)
        self.auc = float(roc_auc_score(y_test, self.classifier.predict_proba(x_test)[:, 1]))
        log.info("Model ready, validation AUC %.3f", self.auc)

    def predict(self, customer: dict) -> float:
        features = build_features(pd.DataFrame([customer]))
        return float(self.classifier.predict_proba(features)[0, 1])
