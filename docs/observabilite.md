# Observabilité : contrat de télémétrie

Configuration Azure (membre 4) : un espace Log Analytics `log-smartdoc` plafonné à 0,2 Go/jour et une ressource Application Insights `appi-smartdoc` basée sur cet espace, dans `rg-projet-smartdoc`. La chaîne de connexion est fournie automatiquement :

- à l'API, par la variable `APPLICATIONINSIGHTS_CONNECTION_STRING` (secret Container Apps, créé par `infra/01-provision.sh`) ;
- à la Function App, par le paramètre d'application du même nom (`--app-insights`).

Elle n'apparaît jamais dans le dépôt.

## Métriques personnalisées attendues

Les requêtes KQL de `infra/kql/` utilisent ces noms. Merci de ne pas les changer sans prévenir le membre 4.

| Métrique | Type OpenTelemetry | Émise par | Attributs | Requête KQL |
| --- | --- | --- | --- | --- |
| `smartdoc.inferences` | Counter (+1 par appel à `/predict`) | API (membre 2) | `model`, `model_version`, `status` (`ok` / `error`) | 1 |
| `smartdoc.model_latency_ms` | Histogram (inférence ONNX seule) | API (membre 2) | `model`, `model_version` | alerte p95 éventuelle |
| `smartdoc.processing_ms` | Histogram (traitement complet d'un message) | worker (membre 3) | `file_name`, `status` | 2 |

La requête 3 (codes HTTP) utilise la table `requests`, remplie automatiquement par l'instrumentation.

## API (FastAPI) : instrumentation minimale

Dépendance : `uv add azure-monitor-opentelemetry` dans `api/`. `configure_azure_monitor()` doit être appelé **avant** `app = FastAPI(...)` pour que les requêtes HTTP soient tracées automatiquement.

```python
import os
from azure.monitor.opentelemetry import configure_azure_monitor
from opentelemetry import metrics

if os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING"):   # absent en local et dans la CI
    configure_azure_monitor()

meter = metrics.get_meter("smartdoc.api")
inferences = meter.create_counter("smartdoc.inferences", unit="1")
model_latency = meter.create_histogram("smartdoc.model_latency_ms", unit="ms")

# dans /predict, après l'inférence :
attrs = {"model": req.model, "model_version": MODEL_VERSION}
inferences.add(1, {**attrs, "status": "ok"})
model_latency.record(inference_ms, attrs)
```

## Functions (worker)

Même principe avec `meter.create_histogram("smartdoc.processing_ms", unit="ms")`, enregistré à la fin de chaque message avec `{"file_name": blob_name, "status": "ok" | "error"}`. Pour la Function App, suivre la documentation « Azure Functions + OpenTelemetry » (paramètre `telemetryMode` dans `host.json`).

## Alerte

`alert-smartdoc-http-errors` (alerte de journal, évaluée toutes les 15 min) envoie un e-mail dès qu'une requête renvoie un code ≥ 400. Pour la déclencher volontairement pendant la démo, voir `infra/README.md`.
