# Pipeline événementiel et tableau de bord (membre 3)

Code : `functions/` (Function App Python 3.12, trois fonctions) et `web/` (site statique `$web`).
La logique métier est dans `functions/pipeline/` et se teste sans Azure ; `function_app.py` ne fait que le câblage.

| Fichier | Rôle |
| --- | --- |
| `functions/function_app.py` | Déclencheurs : `dispatcher` (Event Grid), `worker` (file), `recent` (HTTP GET) ; métriques OpenTelemetry |
| `functions/pipeline/validation.py` | Extension, taille, format réel, dimensions, décodabilité |
| `functions/pipeline/models.py` | Message de file, clés d'idempotence, chemins de sortie, enregistrement Cosmos DB |
| `functions/pipeline/core.py` | Orchestration du dispatcher et du worker, reprises, poison queue |
| `functions/pipeline/azure.py` | Adaptateurs Blob (ETag + versions), Cosmos DB / Table Storage, client HTTP de l'API |
| `functions/host.json` | `maxDequeueCount = 5`, `telemetryMode = OpenTelemetry` |
| `web/` | `index.html`, `style.css`, `app.js` (Chart.js), `config.js` (URL de la Function App), `deploy.sh` |

## 1. Événement reçu par le dispatcher

Abonnement Event Grid `blob-to-dispatcher` (`infra/03-eventgrid.sh`) : `Microsoft.Storage.BlobCreated`, sujet commençant par `/blobServices/default/containers/input/`.

Champs utilisés : `subject` (nom du blob), `data.eTag`, `data.contentLength`, `eventTime` (horodatage du dépôt).

Règles de validation (constantes alignées sur l'API) :

| Règle | Valeur | Motif de rejet |
| --- | --- | --- |
| Extension | `.png`, `.jpg`, `.jpeg` | `extension non acceptée` |
| Taille | 1 octet à 3 000 000 octets (base64 ≤ 4 000 000 caractères, limite de l'API) | `fichier vide` / `trop volumineux` |
| Format réel | PNG ou JPEG, identique à l'extension | `format réel non accepté` / `extension trompeuse` |
| Dimensions | 16 à 2048 px par côté (`MAX_COTE` de l'API) | `dimensions trop grandes / petites` |
| Décodage | Pillow charge réellement les pixels | `image non décodable` / `image corrompue` |

Un fichier **invalide** est recopié dans `rejected/<nom>` avec son motif dans `rejected/<nom>.reason.json`, puis enregistré dans Cosmos DB avec le statut `rejected`. Il apparaît alors dans le tableau de bord.
Si le blob a déjà été remplacé quand l'événement arrive (ETag différent), l'événement est ignoré : la nouvelle version a déclenché son propre événement.

## 2. Message de file `inference-requests`

Seules les métadonnées passent dans la file, jamais l'image elle-même :

```json
{"blob_name": "facture_001.png", "etag": "0x8ABC123", "size_bytes": 42000, "timestamp": "2026-11-24T09:00:00.000Z"}
```

## 3. Traitement par le worker

1. **Doublon ?** Identifiant stable `id = sha256(blob_name | etag)[:32]`. Si Cosmos DB contient déjà cet `id` avec le statut `done`, le message est acquitté sans rien refaire. Une **nouvelle version** du même fichier a un autre ETag, donc un autre `id` : elle est bien traitée, ce n'est pas un doublon.
2. **Lecture de la bonne version** : téléchargement avec la condition `If-Match: <etag>`. Si le blob a changé, la fonction cherche la version d'origine dans les versions du compte (versionnage activé). Si cette version est introuvable, l'échec est définitif : statut `error`, sans reprise.
3. **Appel `POST /predict`** avec un client `httpx` réutilisé. Délais : connexion 15 s, lecture 90 s pour absorber le démarrage à froid de Container Apps. Le `request_id` est lisible et dérivé du nom et de l'`id`.
4. **Persistance**, toujours dans cet ordre : `output/<nom>/<etag>/restored.png`, puis `output/<nom>/<etag>/result.json`, puis upsert Cosmos DB. Les chemins sont déterministes : une reprise écrase les mêmes fichiers. Le message n'est acquitté qu'après l'upsert.

| Erreur | Comportement |
| --- | --- |
| API injoignable, timeout, HTTP 5xx / 408 / 429, réponse incohérente | Exception → la file redélivre le message (tentatives 1 à 5) |
| 5ᵉ échec (`dequeue_count = maxDequeueCount = 5`) | Statut `error` (« poison queue après 5 tentatives ») enregistré, puis le message part dans `inference-requests-poison` |
| HTTP 4xx de l'API (422…), version introuvable, blob supprimé | Échec définitif : statut `error`, message acquitté (une reprise donnerait le même résultat) |
| Message mal formé | Poison queue après 5 tentatives |

## 4. Résultat persistant (Cosmos DB `pipeline/inferences`, clé `/fileName`)

```json
{
  "id": "3f1c…", "fileName": "facture_001.png", "etag": "0x8ABC123", "status": "done",
  "uploadedAt": "2026-11-24T09:00:00.000Z", "processedAt": "2026-11-24T09:00:03.210Z",
  "requestId": "facture_001.png-3f1c…", "model": "ae", "modelVersion": "1.0.0",
  "inputBytes": 42000, "outputBytes": 39000, "inferenceMs": 120, "apiProcessingMs": 145,
  "apiCallMs": 180.4, "workerMs": 260.2, "endToEndMs": 3210.0, "attempts": 1,
  "outputImage": "output/facture_001.png/0x8ABC123/restored.png",
  "outputResult": "output/facture_001.png/0x8ABC123/result.json"
}
```

`status` vaut `done`, `rejected` ou `error`. Pour `rejected` et `error`, le champ `reason` donne le motif. Le document est plat pour rester compatible avec le repli Table Storage (`USE_COSMOS=false`, choisi automatiquement si `COSMOS_ENDPOINT` est absent).

Latences enregistrées : `inferenceMs` (modèle seul, mesuré par l'API), `apiProcessingMs` (traitement dans l'API), `apiCallMs` (appel HTTP vu du worker, démarrage à froid compris), `endToEndMs` (du dépôt dans `input/` à la fin de la persistance).

## 5. `GET /api/recent` et tableau de bord

`recent` renvoie `{"generated_at", "count", "items": [...]}` : les 20 derniers enregistrements triés par `processedAt`, sans les champs internes de Cosmos DB. L'accès est anonyme et en lecture seule, car le dashboard est un site statique sans secret. CORS est limité à l'origine `$web` (`01-provision.sh`). Le navigateur n'accède jamais directement à Cosmos DB ni aux blobs privés.

Le dashboard s'actualise toutes les 30 s. Il affiche les compteurs traités / rejetés / en erreur, la médiane de latence du modèle et la médiane de bout en bout, un graphique (appel API comparé au modèle seul) et l'historique complet.

## 6. Télémétrie (`docs/observabilite.md`)

| Métrique | Type | Attributs |
| --- | --- | --- |
| `smartdoc.processing_ms` | Histogram, un point par message traité par le worker | `file_name`, `status` (`ok` / `error`) |
| `smartdoc.documents` | Counter | `stage` (`dispatcher` / `worker`), `status` |

Les journaux (`smartdoc.*`) tracent chaque décision : valide, rejet et motif, doublon, tentative n/5, passage en poison queue.

## 7. Lancer en local

```bash
cd functions
uv sync                      # Python 3.12 (.python-version)
uv run pytest -q             # 36 tests : validation, valide, invalide, doublon, version, erreur persistante
cp local.settings.json.example local.settings.json   # compléter ; ignoré par Git
func start                   # Azure Functions Core Tools v4 ; az login pour DefaultAzureCredential
```

Tableau de bord en local : servir `web/` (par exemple `python -m http.server 5500 -d web`) et ouvrir `http://localhost:5500/?api=http://localhost:7071`.

## 8. Déploiement

- **Functions** : `deploy.yml` (membre 4) publie `functions/` dès que `function_app.py` existe. Lancer ensuite `infra/03-eventgrid.sh`.
- **Dashboard** : `bash web/deploy.sh` génère `config.js` avec l'URL de la Function App et téléverse les fichiers dans `$web`. Il faut le rôle *Storage Blob Data Contributor* sur le compte (`--auth-mode login`).

## 9. Démonstration des scénarios de fiabilité

```bash
source infra/config.env
# Valide : résultat dans output/ et dans le dashboard en moins d'une minute
az storage blob upload --account-name $ST -c input -n demo/valide.png -f exemple.png --auth-mode login
# Invalide : rejected/demo/invalide.txt + .reason.json, statut « Rejeté »
az storage blob upload --account-name $ST -c input -n demo/invalide.txt -f README.md --auth-mode login
# Doublon : remettre le même message dans la file → journal « doublon ignoré », aucune nouvelle écriture
# Nouvelle version : réimporter valide.png avec --overwrite → nouvel ETag, second traitement distinct
# Erreur persistante : pointer API_URL vers une adresse injoignable, déposer un fichier,
#   observer 5 tentatives puis le message dans inference-requests-poison et le statut « Erreur »
az functionapp config appsettings set -n $FUNC -g $RG --settings API_URL=https://invalide.example -o none
az storage message peek --account-name $ST -q inference-requests-poison --auth-mode login
```
