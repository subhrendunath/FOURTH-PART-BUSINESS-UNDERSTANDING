# FIRST4A-PART-BUSINESS-UNDERSTANDING

This project provides a small FastAPI service for churn prediction using a saved machine learning model.

## Structure

- `app/main.py` - FastAPI application with `/health`, `/predict`, and `/batch_predict` endpoints.
- `train_model.py` - Script to train a churn prediction pipeline and save the model.
- `requirements.txt` - Dependencies for the API and training script.
- `test_api.py` - API tests for the three endpoints.
- `monitoring_plan.md` - Monitoring and model governance plan.
- `data/churn_data.csv` - Example customer churn dataset.

## Setup

1. Create a virtual environment:

```bash
python -m venv venv
```

2. Activate it:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Train the model:

```bash
python train_model.py
```

5. Run the API:

```bash
uvicorn app.main:app --reload
```

## Endpoints

- `GET /health` - Health check for the service.
- `POST /predict` - Predict churn for a single customer.
- `POST /batch_predict` - Predict churn for multiple customers.

## Testing

Run:

```bash
pytest test_api.py
```
## to run API - put code in the browser : http://127.0.0.1:8000/docs