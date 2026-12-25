from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from churn.model import ChurnModel


class Customer(BaseModel):
    tenure_months: int = Field(ge=0)
    monthly_charges: float = Field(ge=0)
    support_tickets: int = Field(ge=0)
    contract: Literal["monthly", "yearly", "two_year"]


def create_app(model: ChurnModel) -> FastAPI:
    app = FastAPI(title="Customer Churn API")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "auc": model.auc}

    @app.post("/predict")
    def predict(customer: Customer) -> dict:
        probability = model.predict(customer.model_dump())
        return {"churn_probability": round(probability, 3), "at_risk": probability >= 0.5}

    return app
