# Monitoring Plan

## Goals

- Monitor service availability and endpoint health.
- Track model drift and data quality.
- Identify changes in churn probability distributions.

## Metrics

- API uptime and response time for `/predict` and `/batch_predict`.
- Error rate for invalid or malformed requests.
- Average predicted churn probability over time.
- Class distribution of predicted churn versus no churn.

## Data Quality Checks

- Ensure required fields are present and within valid ranges.
- Track missing values and schema violations in incoming requests.
- Log invalid values and validation errors for the input model.

## Model Governance

- Save the trained model artifact in `model.pkl`.
- Re-train and validate whenever the data distribution shifts.
- Keep a versioned changelog of model updates.

## Alerts

- Alert when model file is missing or cannot be loaded.
- Alert when prediction latency exceeds acceptable thresholds.
- Alert when API response status is not `200` for health and prediction endpoints.
