#!/usr/bin/env bash
# Publie le tableau de bord dans le conteneur $web du compte de stockage (site statique).
# Génère config.js avec l'URL de la Function App (aucun secret : /api/recent est en lecture seule).
# Usage, depuis la racine du dépôt, connecté à Azure : bash web/deploy.sh
set -euo pipefail
source "$(dirname "$0")/../infra/config.env"

FUNC_URL="https://$(az functionapp show -n "$FUNC" -g "$RG" --query defaultHostName -o tsv)"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cp web/index.html web/style.css web/app.js "$TMP/"
printf 'window.SMARTDOC_CONFIG = { apiBase: "%s" };\n' "$FUNC_URL" > "$TMP/config.js"

az storage blob upload-batch --account-name "$ST" -d '$web' -s "$TMP" --overwrite --auth-mode login -o none
echo "Tableau de bord : $(az storage account show -n "$ST" -g "$RG" --query primaryEndpoints.web -o tsv)"
echo "Source          : $FUNC_URL/api/recent"
