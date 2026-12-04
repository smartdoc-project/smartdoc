#!/usr/bin/env bash
# Étape 3 : abonnement Event Grid BlobCreated (input/) -> fonction dispatcher.
# À lancer APRÈS le premier déploiement des Functions : Event Grid valide le point de terminaison
# à la création, et échoue tant que la fonction dispatcher n'existe pas.
set -euo pipefail
source "$(dirname "$0")/config.env"

az eventgrid event-subscription create -n blob-to-dispatcher \
  --source-resource-id "$(az storage account show -n "$ST" -g "$RG" --query id -o tsv)" \
  --endpoint-type azurefunction \
  --endpoint "$(az functionapp show -n "$FUNC" -g "$RG" --query id -o tsv)/functions/dispatcher" \
  --included-event-types Microsoft.Storage.BlobCreated \
  --subject-begins-with /blobServices/default/containers/input/ \
  -o none

az eventgrid event-subscription show -n blob-to-dispatcher \
  --source-resource-id "$(az storage account show -n "$ST" -g "$RG" --query id -o tsv)" \
  --query "{nom:name, etat:provisioningState, filtre:filter.subjectBeginsWith, types:filter.includedEventTypes}" -o json
