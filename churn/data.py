import logging

import pandas as pd

log = logging.getLogger("churn.data")


def load_customers(path: str) -> pd.DataFrame:
    log.info("Loading customer history from %s", path)
    customers = pd.read_csv(path)
    log.info("Loaded %d customers, %.1f%% churned", len(customers), customers["churned"].mean() * 100)
    return customers
