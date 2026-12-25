# Customer Churn API

A FastAPI service that predicts how likely a customer is to cancel their subscription.

On startup it loads the customer history in `data/customers.csv`, trains a gradient boosting model and serves predictions over HTTP.

## Run it

```bash
pip install -r requirements.txt
python main.py
```

The API listens on `http://0.0.0.0:8000`. No GPU, API key or database is needed.

## Endpoints

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | Model status and validation score |
| POST | `/predict` | Churn probability for one customer |

```bash
curl -X POST http://localhost:8000/predict \
  -H "content-type: application/json" \
  -d '{"tenure_months": 5, "monthly_charges": 79.9, "support_tickets": 4, "contract": "monthly"}'
```

## Layout

```
main.py             starts the server
churn/data.py       loads the customer history
churn/features.py   builds the model's features
churn/model.py      trains the model and makes predictions
churn/api.py        HTTP endpoints
data/customers.csv  customer history
```
