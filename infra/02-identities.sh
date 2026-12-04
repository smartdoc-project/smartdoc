#!/usr/bin/env bash
# Étape 2 : identités et droits. À lancer UNE FOIS par le PROPRIÉTAIRE (Owner) de l'abonnement :
# le rôle Contributor de l'identité GitHub ne peut pas créer d'attributions de rôles.
# --assignee-object-id + --assignee-principal-type évitent toute lecture de l'annuaire Entra ID.
set -euo pipefail
source "$(dirname "$0")/config.env"

ST_ID=$(az storage account show -n "$ST" -g "$RG" --query id -o tsv)
RG_ID=$(az group show -n "$RG" --query id -o tsv)

# ---------------------------------------------------------------- Function App -> Storage / Cosmos
echo "== Identité attribuée par le système de $FUNC"
az functionapp identity assign -n "$FUNC" -g "$RG" -o none
PID=$(az functionapp identity show -n "$FUNC" -g "$RG" --query principalId -o tsv)

ROLES=("Storage Blob Data Owner" "Storage Queue Data Contributor")
[ "$USE_COSMOS" != "true" ] && ROLES+=("Storage Table Data Contributor")
for r in "${ROLES[@]}"; do
  echo "  $r sur $ST"
  az role assignment create --role "$r" --assignee-object-id "$PID" \
    --assignee-principal-type ServicePrincipal --scope "$ST_ID" -o none
done

if [ "$USE_COSMOS" = "true" ]; then
  # Plan de données Cosmos DB : Built-in Data Contributor (ce n'est pas un rôle Azure RBAC)
  echo "  Cosmos DB Built-in Data Contributor sur $COSMOS"
  az cosmosdb sql role assignment create -a "$COSMOS" -g "$RG" --scope / \
    --principal-id "$PID" --role-definition-id 00000000-0000-0000-0000-000000000002 -o none
fi

# ---------------------------------------------------------------- GitHub Actions -> Azure (OIDC)
echo "== Identité managée $ID pour GitHub Actions (aucun secret, aucun droit Entra ID nécessaire)"
az identity create -n "$ID" -g "$RG" -l "$LOC" --tags projet=dscc "equipe=$EQ" -o none
# Le sujet doit correspondre EXACTEMENT au job : deploy.yml utilise l'environnement "production"
az identity federated-credential create -n github-production --identity-name "$ID" -g "$RG" \
  --issuer https://token.actions.githubusercontent.com \
  --subject "repo:$GH_REPO:environment:production" \
  --audiences api://AzureADTokenExchange -o none
# Moindre privilège : Contributor sur le seul groupe de ressources du projet
az role assignment create --role Contributor \
  --assignee-object-id "$(az identity show -n "$ID" -g "$RG" --query principalId -o tsv)" \
  --assignee-principal-type ServicePrincipal --scope "$RG_ID" -o none

echo
echo "À renseigner dans GitHub > Settings > Secrets and variables > Actions"
echo "  Secrets (identifiants non sensibles) :"
echo "    AZURE_CLIENT_ID       = $(az identity show -n "$ID" -g "$RG" --query clientId -o tsv)"
echo "    AZURE_TENANT_ID       = $(az account show --query tenantId -o tsv)"
echo "    AZURE_SUBSCRIPTION_ID = $(az account show --query id -o tsv)"
echo "  Variables :"
echo "    AZURE_RG  = $RG"
echo "    ACA_NAME  = $ACA"
echo "    FUNC_NAME = $FUNC"
echo "Puis créez l'environnement 'production' avec un relecteur obligatoire (Settings > Environments)."
echo "Les attributions de rôles peuvent mettre quelques minutes à être prises en compte."
