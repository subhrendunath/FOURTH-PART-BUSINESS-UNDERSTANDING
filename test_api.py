from pathlib import Path
import joblib
import pytest
from fastapi.testclient import TestClient

from app.main import app, MODEL_PATH

client = TestClient(app)


@pytest.fixture(autouse=True)
def ensure_model_exists():
    if not MODEL_PATH.exists():
        root = Path(__file__).resolve().parent
        model_script = root / "train_model.py"
        assert model_script.exists(), "train_model.py must exist in the project root"
        import subprocess

        result = subprocess.run(
            ["python", str(model_script)], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True


def test_predict_endpoint():
    response = client.post(
        "/predict",
        json={
            "age": 37,
            "tenure": 8,
            "monthly_charges": 89.10,
            "contract_type": "Month-to-month",
            "internet_service": "Fiber optic",
            "payment_method": "Electronic check",
            "senior_citizen": False,
            "partner": False,
            "dependents": False,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert "churn_probability" in payload
    assert payload["predicted_class"] in {"churn", "no_churn"}
    assert isinstance(payload["risk_illustration"], str)


def test_batch_predict_endpoint():
    response = client.post(
        "/batch_predict",
        json={
            "customers": [
                {
                    "age": 34,
                    "tenure": 12,
                    "monthly_charges": 56.95,
                    "contract_type": "Month-to-month",
                    "internet_service": "Fiber optic",
                    "payment_method": "Electronic check",
                    "senior_citizen": False,
                    "partner": True,
                    "dependents": False,
                },
                {
                    "age": 52,
                    "tenure": 34,
                    "monthly_charges": 42.30,
                    "contract_type": "One year",
                    "internet_service": "DSL",
                    "payment_method": "Bank transfer",
                    "senior_citizen": True,
                    "partner": False,
                    "dependents": False,
                },
            ]
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert "predictions" in payload
    assert len(payload["predictions"]) == 2
    for item in payload["predictions"]:
        assert item["predicted_class"] in {"churn", "no_churn"}
        assert isinstance(item["churn_probability"], float)
        assert isinstance(item["risk_illustration"], str)
