#!/usr/bin/env bash
# Étape 1 : créer toutes les ressources du socle dans l'abonnement d'intégration.
# Prérequis : infra/config.env complété ; la CI a publié l'image $IMAGE sur GHCR et le paquet est public.
# Usage (Cloud Shell ou Azure CLI locale, depuis la racine du dépôt) : bash infra/01-provision.sh
set -euo pipefail
source "$(dirname "$0")/config.env"

TAGS=(projet=dscc "equipe=$EQ")

echo "== Groupe de ressources $RG ($LOC)"
az group create -n "$RG" -l "$LOC" --tags "${TAGS[@]}" -o none

# ---------------------------------------------------------------- Cosmos DB (en premier)
# Service le plus souvent refusé faute de capacité : il valide la région tôt (sujet, 3.2).
# Free Tier : option à la création seulement, un seul compte Free Tier par abonnement.
if [ "$USE_COSMOS" = "true" ]; then
  echo "== Cosmos DB Free Tier $COSMOS"
  az cosmosdb create -n "$COSMOS" -g "$RG" --enable-free-tier true \
    --locations regionName="$LOC" failoverPriority=0 isZoneRedundant=False \
    --tags "${TAGS[@]}" -o none
  az cosmosdb sql database create -a "$COSMOS" -g "$RG" -n pipeline --throughput 400 -o none
  az cosmosdb sql container create -a "$COSMOS" -g "$RG" -d pipeline -n inferences \
    --partition-key-path /fileName -o none
fi

# ---------------------------------------------------------------- Stockage
echo "== Compte de stockage $ST"
az storage account create -n "$ST" -g "$RG" -l "$LOC" --sku Standard_LRS --kind StorageV2 \
  --access-tier Hot --min-tls-version TLS1_2 --allow-blob-public-access false \
  --tags "${TAGS[@]}" -o none
az storage account blob-service-properties update -n "$ST" -g "$RG" --enable-versioning true -o none
for c in input output rejected models; do
  az storage container create --account-name "$ST" -n "$c" -o none
done
for q in inference-requests inference-requests-poison; do
  az storage queue create --account-name "$ST" -n "$q" -o none
done
az storage blob service-properties update --account-name "$ST" --static-website \
  --index-document index.html -o none
if [ "$USE_COSMOS" != "true" ]; then
  az storage table create --account-name "$ST" -n inferences -o none
fi
WEB_URL=$(az storage account show -n "$ST" -g "$RG" --query primaryEndpoints.web -o tsv)
WEB_ORIGIN=${WEB_URL%/}

# ---------------------------------------------------------------- Supervision (avant le reste)
# Espace plafonné à 0,2 Go/jour DANS le groupe : sinon la CLI en crée un sans plafond, ailleurs.
echo "== Log Analytics $LAW (plafond 0,2 Go/jour) + Application Insights $AI"
az monitor log-analytics workspace create -g "$RG" -n "$LAW" -l "$LOC" --quota 0.2 \
  --tags "${TAGS[@]}" -o none
LAW_ID=$(az monitor log-analytics workspace show -g "$RG" -n "$LAW" --query id -o tsv)
az monitor app-insights component create --app "$AI" -g "$RG" -l "$LOC" --workspace "$LAW_ID" \
  --tags "${TAGS[@]}" -o none
AI_CS=$(az monitor app-insights component show --app "$AI" -g "$RG" --query connectionString -o tsv)

# ---------------------------------------------------------------- Container Apps
echo "== Environnement Container Apps $ENV (un seul autorisé par abonnement)"
az containerapp env create -n "$ENV" -g "$RG" -l "$LOC" \
  --logs-workspace-id "$(az monitor log-analytics workspace show -g "$RG" -n "$LAW" --query customerId -o tsv)" \
  --logs-workspace-key "$(az monitor log-analytics workspace get-shared-keys -g "$RG" -n "$LAW" --query primarySharedKey -o tsv)" \
  --tags "${TAGS[@]}" -o none
ENV_ID=$(az containerapp env show -n "$ENV" -g "$RG" --query id -o tsv)

echo "== API $ACA : 0,25 vCPU / 0,5 Gio, 0 à 2 réplicas, sondes sur /health"
# Les sondes ne sont pas disponibles en options de ligne de commande : on passe par un YAML temporaire.
# La chaîne de connexion Application Insights devient un secret Container Apps (jamais dans le dépôt).
TMP_YAML=$(mktemp --suffix .yaml)
trap 'rm -f "$TMP_YAML"' EXIT
cat > "$TMP_YAML" <<EOF
location: $LOC
tags:
  projet: dscc
  equipe: $EQ
properties:
  managedEnvironmentId: $ENV_ID
  configuration:
    activeRevisionsMode: Single
    ingress:
      external: true
      targetPort: 8000
      transport: auto
      allowInsecure: false
    secrets:
      - name: appinsights-connection-string
        value: "$AI_CS"
  template:
    containers:
      - name: api
        image: $IMAGE
        resources:
          cpu: 0.25
          memory: 0.5Gi
        env:
          - name: APPLICATIONINSIGHTS_CONNECTION_STRING
            secretRef: appinsights-connection-string
          - name: OTEL_SERVICE_NAME
            value: smartdoc-api
        probes:
          - type: Liveness
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 10
            periodSeconds: 30
            failureThreshold: 3
          - type: Readiness
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 5
            periodSeconds: 10
            failureThreshold: 3
    scale:
      minReplicas: 0
      maxReplicas: 2
      rules:
        - name: http-scale
          http:
            metadata:
              concurrentRequests: "10"
EOF
az containerapp create -n "$ACA" -g "$RG" --yaml "$TMP_YAML" -o none
API_URL="https://$(az containerapp show -n "$ACA" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)"

# ---------------------------------------------------------------- Function App
echo "== Function App $FUNC (Flex Consumption, Python 3.12, 512 Mo)"
az functionapp create -n "$FUNC" -g "$RG" --storage-account "$ST" --app-insights "$AI" \
  --flexconsumption-location "$LOC" --runtime python --runtime-version 3.12 \
  --instance-memory 512 --tags "${TAGS[@]}" -o none

# Paramètres lus par function_app.py (membre 3). Connexions par identité : aucune clé ici.
SETTINGS=(
  "API_URL=$API_URL"
  "STORAGE__blobServiceUri=https://$ST.blob.core.windows.net"
  "STORAGE__queueServiceUri=https://$ST.queue.core.windows.net"
  "STORAGE__tableServiceUri=https://$ST.table.core.windows.net"
  "STORAGE_ACCOUNT_NAME=$ST"
  "QUEUE_NAME=inference-requests"
)
if [ "$USE_COSMOS" = "true" ]; then
  SETTINGS+=(
    "COSMOS_ENDPOINT=$(az cosmosdb show -n "$COSMOS" -g "$RG" --query documentEndpoint -o tsv)"
    "COSMOS_DATABASE=pipeline"
    "COSMOS_CONTAINER=inferences"
  )
fi
az functionapp config appsettings set -n "$FUNC" -g "$RG" --settings "${SETTINGS[@]}" -o none

# CORS : seule l'origine du tableau de bord peut appeler /api/recent
az functionapp cors add -n "$FUNC" -g "$RG" --allowed-origins "$WEB_ORIGIN" -o none

echo
echo "Ressources créées."
echo "  API            : $API_URL/version"
echo "  Tableau de bord: $WEB_URL"
echo "  Function App   : https://$(az functionapp show -n "$FUNC" -g "$RG" --query defaultHostName -o tsv)"
echo "Étape suivante  : bash infra/02-identities.sh (propriétaire de l'abonnement)"
