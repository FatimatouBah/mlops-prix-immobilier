import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("MODEL_PATH", "models/model.joblib")
from fastapi.testclient import TestClient
import api

client = TestClient(api.app)
EXEMPLE = {"type_bien": "appartement", "surface": 62, "pieces": 3, "surface_terrain": 0, "longitude": 2.37, "latitude": 48.69}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_valide():
    r = client.post("/predict", json=EXEMPLE)
    assert r.status_code == 200
    corps = r.json()
    assert 20_000 < corps["prix_estime"] < 3_000_000
    assert corps["prix_m2"] > 0


def test_predict_refuse_surface_absurde():
    r = client.post("/predict", json={**EXEMPLE, "surface": 5000})
    assert r.status_code == 422


def test_predict_refuse_type_inconnu():
    r = client.post("/predict", json={**EXEMPLE, "type_bien": "chateau"})
    assert r.status_code == 422


def test_model_info():
    r = client.get("/model-info")
    assert r.status_code == 200 and "features" in r.json()


def test_rechargement_automatique_du_modele(tmp_path, monkeypatch):
    import shutil, time
    copie = tmp_path / "model.joblib"
    shutil.copy(api.MODEL_PATH, copie)
    monkeypatch.setattr(api, "MODEL_PATH", str(copie))
    api.etat.update(modele=None, mtime=None, verif=0.0)
    assert client.get("/health").json()["status"] == "ok"
    avant = api.etat["mtime"]
    time.sleep(0.05)
    os.utime(copie, None)          # le fichier est remplace par une nouvelle version
    api.etat["verif"] = 0.0         # on n'attend pas les 2 s de verification
    assert client.post("/predict", json=EXEMPLE).status_code == 200
    assert api.etat["mtime"] != avant
