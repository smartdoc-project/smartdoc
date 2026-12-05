import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from main import MODEL_VERSION, app

client = TestClient(app)

def image_base64():
    buffer = io.BytesIO()
    Image.new("L", (64, 64), 200).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()

def test_predict_succes():
    reponse = client.post("/predict", json={
        "request_id": "doc-001", "model": "ae", "image_base64": image_base64()})
    assert reponse.status_code == 200
    assert reponse.json()["model_version"] == MODEL_VERSION

def test_predict_entree_invalide():
    reponse = client.post("/predict", json={
        "request_id": "doc-002", 
        "model": "ae", 
        "image_base64": "pas-une-image"
  })
    assert reponse.status_code == 422

def test_predict_corps_absent():
    reponse = client.post("/predict")
    assert reponse.status_code == 422