import logging
import os

import uvicorn

from churn.api import create_app
from churn.data import load_customers
from churn.model import ChurnModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("churn")


def main() -> None:
    port = int(os.getenv("PORT", "8000"))
    log.info("Starting Customer Churn API")
    customers = load_customers(os.getenv("DATA_PATH", "data/customers.csv"))
    model = ChurnModel()
    model.train(customers)
    log.info("Serving on 0.0.0.0:%d", port)
    uvicorn.run(create_app(model), host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
