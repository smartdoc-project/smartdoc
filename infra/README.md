# Infrastructure et déploiement (membre 4)

Scripts Azure CLI commentés, à lancer depuis la racine du dépôt, dans Cloud Shell (Bash) ou avec Azure CLI en local, **connecté à l'abonnement d'intégration**. Chaque script correspond à une étape et ne se lance qu'une fois.

| Script | Rôle | Qui |
| --- | --- | --- |
| `00-region.sh` | Régions autorisées ∩ Flex Consumption, enregistrement des fournisseurs | Propriétaire de l'abonnement |
| `01-provision.sh` | Groupe, Cosmos DB, stockage, Log Analytics, App Insights, Container Apps, Function App | Propriétaire |
| `02-identities.sh` | Rôles de la Function App, identité GitHub + OIDC (Contributor sur le groupe) | Propriétaire (seul à pouvoir attribuer des rôles) |
| `03-eventgrid.sh` | Abonnement Event Grid `BlobCreated` sur `input/` → `dispatcher` | Après le 1er déploiement des Functions |
| `04-observability.sh` | Budget 25 $ (20/50/80 %), groupe d'actions, alerte | Propriétaire |
| `kql/` | Les 3 requêtes KQL du README | — |
| `05-demo.sh` | Démonstration de bout en bout et preuves dans `docs/preuves/` (voir ci-dessous) | Après 01 à 04 et le déploiement |
| `99-cleanup.sh` | Suppression du groupe et preuves | Après la soutenance |

## Mise en place, dans l'ordre

1. **Première image.** Fusionner cette branche dans `main` : la CI publie `ghcr.io/smartdoc-project/smartdoc/api:0.1.0` (et `:<SHA>`). Sur GitHub, ouvrir le paquet `smartdoc/api` (onglet *Packages* de l'organisation) ▷ *Package settings* ▷ *Change visibility* ▷ **Public**, pour que Container Apps le récupère sans identifiants.
2. **Configuration.** `cp infra/config.env.example infra/config.env`, puis compléter (`config.env` est ignoré par Git).
3. `bash infra/00-region.sh` : choisir `LOC`, puis la reporter dans `config.env`.
4. `bash infra/01-provision.sh`. En cas d'échec de capacité ou de quota (Cosmos DB, 429 sur le plan), réessayer une fois, sinon changer de région autorisée et le noter dans le journal de temps. Si Cosmos DB reste refusé, passer `USE_COSMOS=false` (Table Storage).
5. `bash infra/02-identities.sh`, puis, sur GitHub :
   - *Settings ▷ Secrets and variables ▷ Actions* : secrets `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` ; variables `AZURE_RG`, `ACA_NAME`, `FUNC_NAME` (valeurs affichées par le script) ;
   - *Settings ▷ Environments ▷ New environment* `production` ▷ *Required reviewers* (un autre membre).
6. **Déploiement continu.** Chaque push sur `main` → `CI` (ruff, pytest, image, GHCR) → `Deploy` attend l'approbation → mise à jour de Container Apps → vérification de `GET /version` (le champ `commit` doit valoir le SHA) → déploiement de la Function App (dès que `functions/function_app.py` existe).
7. `bash infra/03-eventgrid.sh` une fois la fonction `dispatcher` déployée.
8. `bash infra/04-observability.sh`.

## Paramètres fournis à la Function App (contrat avec le membre 3)

| Paramètre | Valeur | Usage |
| --- | --- | --- |
| `API_URL` | `https://api-smartdoc.<...>.azurecontainerapps.io` | appel `POST /predict` |
| `STORAGE__blobServiceUri`, `STORAGE__queueServiceUri`, `STORAGE__tableServiceUri` | URI du compte | connexion **par identité** : `connection="STORAGE"` dans les déclencheurs et liaisons |
| `STORAGE_ACCOUNT_NAME`, `QUEUE_NAME` | `st...`, `inference-requests` | clients du SDK (`DefaultAzureCredential`) |
| `COSMOS_ENDPOINT`, `COSMOS_DATABASE`, `COSMOS_CONTAINER` | `https://cosmos-...`, `pipeline`, `inferences` | `CosmosClient(endpoint, DefaultAzureCredential())` |
| `APPLICATIONINSIGHTS_CONNECTION_STRING` | créé par `--app-insights` | télémétrie |

Aucune clé ni chaîne de connexion de données : l'identité de la Function App a les rôles *Storage Blob Data Owner*, *Storage Queue Data Contributor* et *Cosmos DB Built-in Data Contributor*. `maxDequeueCount = 5` se règle dans `functions/host.json`.

## Démonstration et preuves en une commande

`infra/05-demo.sh` dépose les documents de `infra/demo/` dans `input/` et attend leur traitement via `GET /api/recent`. Il enregistre ensuite toutes les preuves dans `docs/preuves/<date>/` : réponses de l'API, images restaurées, motifs de rejet, JSON du tableau de bord, résultats des trois requêtes KQL.

| Document de `infra/demo/` | Résultat attendu |
| --- | --- |
| `facture_photocopie.png`, `lettre_fax.png`, `fiche_produit_abimee.jpg` | `done` : `output/<nom>/<etag>/restored.png` et `result.json` (les trois sont déposés ensemble, l'API les traite l'un après l'autre) |
| `invalide.txt`, `trop_grand.png` (3000 px), `corrompu.png` (PNG tronqué) | `rejected` : copie et `.reason.json` dans `rejected/` |
| Même message remis dans la file | doublon ignoré, un seul enregistrement |
| `facture_photocopie.png` déposé à nouveau | nouvel ETag : second traitement distinct |
| `--erreur` : message auquel il manque les champs attendus par le worker | Après les 5 tentatives configurées, le script recherche ce message dans `inference-requests-poison`. La validation échoue avant la création d'un enregistrement. |

`facture_photocopie_reference.png` est la version propre de la facture, pour comparer le résultat à la référence. Avec le modèle 1.1.0, le PSNR passe de 15,1 dB pour la page déposée à 35,7 dB pour la page restaurée.

```bash
source infra/config.env
az extension add --name application-insights
# Rôles sur les données du compte de stockage, une fois (le rôle Owner ne suffit pas pour --auth-mode login)
ME=$(az ad signed-in-user show --query id -o tsv)
STID=$(az storage account show -n $ST -g $RG --query id -o tsv)
az role assignment create --assignee $ME --role "Storage Blob Data Contributor" --scope $STID
az role assignment create --assignee $ME --role "Storage Queue Data Contributor" --scope $STID

bash infra/05-demo.sh                 # valide, invalides, doublon, nouvelle version, KQL
bash infra/05-demo.sh --erreur        # en plus : message invalide et file poison
bash infra/05-demo.sh --alerte        # en plus : envoie trois requêtes HTTP 422 pour l'alerte
bash infra/05-demo.sh --replicas      # après ~5 min sans trafic : scale-to-zero
```

Le compte doit pouvoir lire les traces Application Insights. Le script attend la trace du doublon avant de redéposer la facture. Pour l'option `--alerte`, vérifier la notification dans Azure ou dans la boîte du groupe d'actions.

## Preuves à capturer pour le README et la vidéo

```bash
source infra/config.env
FQDN=$(az containerapp show -n $ACA -g $RG --query properties.configuration.ingress.fqdn -o tsv)

# API accessible depuis Internet + commit déployé
curl -s https://$FQDN/version

# Scale-to-zero : après ~5 min sans trafic, la liste des réplicas est vide
az containerapp replica list -n $ACA -g $RG -o table

# Déclencher l'alerte volontairement (422 : image invalide), puis attendre l'e-mail (≤ 15-20 min)
for i in 1 2 3; do
  curl -s -o /dev/null -w "%{http_code}\n" -X POST https://$FQDN/predict \
    -H "Content-Type: application/json" -d '{"request_id":"alerte-demo","model":"ae","image_base64":"pas-une-image"}'
done

# Dépôts de test (après déploiement des Functions et de Event Grid)
az storage blob upload --account-name $ST -c input -n test-valide.png -f <image.png> --auth-mode login
az storage blob upload --account-name $ST -c input -n test-invalide.txt -f README.md --auth-mode login
```

Les requêtes KQL se lancent dans *Application Insights ▷ Journaux* (copier le contenu de `infra/kql/*.kql`).

## Restrictions Azure for Students prises en compte

| Restriction | Choix |
| --- | --- |
| Aucun droit Entra ID (pas de service principal) | Identité managée attribuée par l'utilisateur + informations d'identification fédérées (OIDC) |
| `az acr build` interdit (ACR Tasks) | Image construite par GitHub Actions, publiée sur GHCR (gratuit) |
| Le rôle Contributor ne peut pas attribuer de rôles | `02-identities.sh` lancé une fois par le propriétaire ; l'identité GitHub reste Contributor sur le seul groupe |
| Un seul environnement Container Apps | Un environnement, une application API |
| Cosmos DB : régions EUAP dans le portail, capacité | Création en CLI, en premier ; repli Table Storage (`USE_COSMOS=false`) |
| Static Web Apps souvent hors région | Tableau de bord dans le conteneur `$web` du compte de stockage |
| Log Analytics créé ailleurs sans plafond par la CLI | Espace créé explicitement dans le groupe, plafond 0,2 Go/jour |
