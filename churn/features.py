import pandas as pd

NUMERIC = ["tenure_months", "monthly_charges", "support_tickets"]
CONTRACTS = ["monthly", "yearly", "two_year"]


def build_features(customers: pd.DataFrame) -> pd.DataFrame:
    features = customers[NUMERIC].astype(float)
    for contract in CONTRACTS:
        features[f"contract_{contract}"] = (customers["contract"] == contract).astype(int)
    features["charges_per_month_of_tenure"] = features["monthly_charges"] / (features["tenure_months"] + 1)
    return features
