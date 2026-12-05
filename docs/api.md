# API d'inférence SmartDoc (`api/`)

Service FastAPI qui restaure une image de document (niveaux de gris) avec l'autoencodeur exporté en ONNX. Il est appelé par le worker (`functions/`) et déployé sur Azure Container Apps.

Responsable : M2 (Ines). Modèle : M1 (Phil). Déploiement et télémétrie : M4 (Patrick).

## Lancer en local

```powershell
cd api
uv sync
uv run uvicorn main:app --reload
```

Documentation interactive : http://127.0.0.1:8000/docs

Le modèle est lu dans `api/models/smartdoc_ae.onnx` (produit par `model/export.py`). S'il est absent, l'API démarre quand même en **mode mock** : `/predict` renvoie l'image reçue, convertie en niveaux de gris, et `model_version` vaut `"mock"`. C'est le cas dans la CI.

## Variables d'environnement

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `MODEL_PATH` | `models/smartdoc_ae.onnx` | Chemin du modèle ONNX |
| `APP_VERSION` | `0.1.0` | Version de l'API, injectée par la CI |
| `GIT_SHA` | `local` | Commit déployé, injecté par la CI |
| `APPLICATIONINSIGHTS_CONNECTION_STRING` | absente | Active l'envoi de la télémétrie vers Application Insights (sur Azure uniquement) |
| `PORT` | `8000` | Port d'écoute dans le conteneur |

## Routes

| Route | Rôle |
| --- | --- |
| `GET /health` | État de l'API et du modèle (sondes readiness/liveness) |
| `GET /version` | Versions de l'API et du modèle |
| `POST /predict` | Restauration d'une image |
| `GET /metrics` | Nombre d'appels et latence moyenne, depuis le démarrage du processus |

### `GET /health`

```json
{ "status": "ok", "model_loaded": true, "model_load_ms": 151.68 }
```

`model_load_ms` est le temps de chargement du modèle ONNX au démarrage.

### `GET /version`

```json
{ "api_version": "0.1.0", "commit": "local", "models": { "ae": "1.0.0" } }
```

La version du modèle est lue dans les métadonnées du fichier ONNX.

### `POST /predict`

Requête :

```json
{
  "request_id": "doc-001-etag",
  "model": "ae",
  "image_base64": "iVBORw0KGgo..."
}
```

| Champ | Contraintes |
| --- | --- |
| `request_id` | Texte, 1 à 200 caractères. Renvoyé tel quel dans la réponse. |
| `model` | `"ae"` uniquement (valeur par défaut). |
| `image_base64` | Image PNG ou JPEG encodée en base64, 4 000 000 caractères maximum (environ 3 Mo), côté le plus long ≤ 2048 px. |

Réponse (200) :

```json
{
  "request_id": "doc-001-etag",
  "model": "ae",
  "model_version": "1.0.0",
  "restored_image_base64": "iVBORw0KGgo...",
  "inference_ms": 366.18,
  "processing_ms": 385.61
}
```

- `restored_image_base64` : image restaurée, en PNG niveaux de gris, de même taille que l'entrée.
- `inference_ms` : temps de l'inférence ONNX seule.
- `processing_ms` : temps total dans l'API (décodage, inférence, encodage PNG).

Traitement : décodage base64, vérification du format et de la taille, conversion en niveaux de gris, restauration par `inference.py` (tuiles de 256 px avec 32 px de recouvrement, recollées avec une fenêtre de Hann), encodage PNG.

### `GET /metrics`

```json
{ "calls": 3, "avg_latency_ms": 444.85 }
```

Compteurs du processus seulement ; les statistiques globales sont dans Application Insights.

## Codes d'erreur

| Code | Cas |
| --- | --- |
| 422 | Corps absent ou JSON invalide ; champ manquant ; `model` différent de `"ae"` ; `image_base64` trop long |
| 422 | `image invalide` : base64 incorrect ou contenu qui n'est pas une image |
| 422 | `PNG ou JPEG de 2048 px maximum` : autre format, ou côté le plus long > 2048 px |

Les limites (2048 px, 3 Mo) sont les mêmes que celles du dispatcher (`functions/pipeline/validation.py`).

## Télémétrie

Sur Azure, `configure_azure_monitor()` trace automatiquement les requêtes HTTP (table `requests`). L'API émet aussi les métriques définies dans `docs/observabilite.md` :

| Métrique | Type | Attributs |
| --- | --- | --- |
| `smartdoc.inferences` | Compteur, +1 par appel à `/predict` | `model`, `model_version`, `status` (`ok` / `error`) |
| `smartdoc.model_latency_ms` | Histogramme, inférence ONNX seule | `model`, `model_version` |

## Tests

```powershell
cd api
uv run pytest -q
uv run ruff check .
```

Trois tests : succès (200), entrée invalide (422), corps absent (422). Ils passent avec ou sans fichier ONNX.

## Latence

| Environnement | Image | `inference_ms` | `processing_ms` |
| --- | --- | --- | --- |
| PC local (Windows), modèle non entraîné | 640 × 896 | ≈ 370 ms | ≈ 385 ms |
| Azure Container Apps (0,25 vCPU, 0,5 Gio) | à mesurer | à mesurer | à mesurer |

Le worker attend au plus 90 s une réponse. La taille maximale acceptée (`MAX_COTE` dans `main.py`) sera ajustée après la mesure sur Azure.
