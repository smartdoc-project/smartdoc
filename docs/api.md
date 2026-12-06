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

Le modèle est lu dans `api/models/smartdoc_ae.onnx` (produit par `model/export.py`). Ce fichier est versionné dans le dépôt : c'est la version 1.1.0 (1,5 M de paramètres, 6,9 Mo), dimensionnée pour 0,25 vCPU. L'image Docker construite par la CI l'embarque donc et sert le vrai modèle. Les poids et un modèle plus grand (1.0.0, qualité maximale mais trop lent pour Container Apps) sont aussi publiés sur [Scarbote/smartdoc-ae](https://huggingface.co/Scarbote/smartdoc-ae). Si le fichier est absent, l'API démarre quand même en **mode mock** : `/predict` renvoie l'image reçue, convertie en niveaux de gris, et `model_version` vaut `"mock"`.

## Variables d'environnement

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `MODEL_PATH` | `models/smartdoc_ae.onnx` | Chemin du modèle ONNX |
| `APP_VERSION` | `0.1.0` | Version de l'API, injectée par la CI |
| `GIT_SHA` | `local` | Commit déployé, injecté par la CI |
| `APPLICATIONINSIGHTS_CONNECTION_STRING` | absente | Active l'envoi de la télémétrie vers Application Insights (sur Azure uniquement) |
| `ORT_THREADS` | `1` | Nombre de threads d'ONNX Runtime (1 recommandé avec 0,25 vCPU, voir Latence) |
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

Mesures du 5 décembre 2026, modèle non entraîné (même architecture par défaut que l'AE de M1), page de texte synthétique.

| Environnement | Image | `inference_ms` | `processing_ms` |
| --- | --- | --- | --- |
| PC local (Windows), tous les cœurs | 640 × 896 | ≈ 370 ms | ≈ 385 ms |
| Docker `--cpus=0.25 --memory=512m`, ONNX Runtime **multi-thread** (défaut) | 640 × 896 | ≈ 56 000 – 61 000 ms | ≈ 60 000 – 64 000 ms |
| Docker `--cpus=0.25 --memory=512m`, ONNX Runtime **1 thread** | 640 × 896 | ≈ 5 700 ms | ≈ 6 100 ms |
| Docker `--cpus=0.25 --memory=512m`, ONNX Runtime **1 thread** | 1280 × 1792 | ≈ 23 700 ms | ≈ 24 600 ms |
| Docker `--cpus=0.25 --memory=512m`, ONNX Runtime **1 thread** | 1448 × 2048 | ≈ 27 800 ms | ≈ 28 800 ms |
| Azure Container Apps (0,25 vCPU, 0,5 Gio), mesure réelle, modèle 1.1.0, 6 décembre 2026 | 1240 × 1754 | ≈ 17 700 à 18 000 ms | ≈ 17 800 à 18 100 ms |

Le conteneur Docker reproduit les limites de Container Apps (0,25 vCPU, 0,5 Gio). Le premier appel après le démarrage est plus lent (≈ 9 s pour 640 × 896).

**Pourquoi 1 thread.** Par défaut, ONNX Runtime lance un thread par cœur visible de la machine hôte, alors que le conteneur n'a droit qu'à un quart de cœur : les threads se gênent et le système les freine en permanence. Avec un seul thread (`ORT_THREADS=1`, valeur par défaut de l'API), la restauration est environ 10 fois plus rapide (60 s → 6 s) et le chargement du modèle passe de 3,8 s à 0,2 s.

**Modèle 1.1.0.** Mesures du 6 décembre 2026, conteneur de l'API construit avec le modèle et lancé avec `docker run --cpus=0.25 --memory=512m`, ONNX Runtime à 1 thread (machine hôte ARM, DGX Spark) :

| Image | `inference_ms` | `processing_ms` |
| --- | --- | --- |
| Page A4 synthétique, 1240 × 1754 | ≈ 19 500 ms | ≈ 19 600 ms |
| Image maximale acceptée, 1448 × 2048 | ≈ 24 700 ms | ≈ 25 100 ms |
| Vrai scan (DESCAN-18K), 1024 × 1024 | ≈ 9 800 ms | ≈ 10 100 ms |

Le pic mémoire du conteneur est de 252 Mo sur 512. `Restorer` traite une tuile de 256 × 256 à la fois (`batch_size=1`) : avec des lots de 4 tuiles, la même page prenait 36 s et 497 Mo, à la limite de la mémoire du conteneur.

**Conclusion.** Avec 1 thread et le modèle 1.1.0, même une image de 2048 px est restaurée en environ 25 s, sous le délai de 90 s du worker : `MAX_COTE = 2048` est conservé. Mesure réelle sur Azure Container Apps après déploiement du commit `d54dd8c` : environ 18 s par page A4 (`inference_ms` de 18 000 puis 17 700 ms), conforme aux mesures en conteneur. Le modèle se charge en 0,75 s au démarrage. Une page met tout de même plusieurs secondes : à prendre en compte pour la démonstration et le démarrage à froid (scale-to-zero).

**Démarrage à froid sur Azure.** Mesures du 6 décembre 2026, modèle 1.1.0, page A4 synthétique (1240 × 1754), envoyée depuis un navigateur à Paris. Temps total vu du client, comparé au temps passé dans l'API :

| Situation | `inference_ms` | `processing_ms` | Temps total vu du client |
| --- | ---: | ---: | ---: |
| Inférence chaude (conteneur déjà allumé) | ≈ 17 800 à 18 000 | ≈ 18 700 à 18 800 | ≈ 18,9 à 19,0 s |
| Démarrage à froid (après 15 min sans appel, scale-to-zero) | 16 430 | 16 514 | **22,6 s** |
| Appel suivant, juste après le démarrage à froid | 15 720 | 15 791 | 16,0 s |

Le démarrage à froid ajoute environ **6 s** (démarrage du conteneur et chargement du modèle) au temps d'inférence. Le délai de bout en bout reste donc d'environ 23 s, largement sous les 90 s du worker et sous la minute demandée pour la démonstration. L'écart d'environ 2 s entre les séries d'inférence chaude vient de la variabilité du CPU partagé de Container Apps.
