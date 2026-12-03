#!/usr/bin/env bash
# Étape 4 : budget du projet (25 $, alertes à 20/50/80 %) et alerte Application Insights par e-mail.
# Rappel : un budget envoie des e-mails, il n'arrête rien.
set -euo pipefail
source "$(dirname "$0")/config.env"

RG_ID=$(az group show -n "$RG" --query id -o tsv)
AI_ID=$(az monitor app-insights component show --app "$AI" -g "$RG" --query id -o tsv)

# ---------------------------------------------------------------- Budget sur le groupe du projet
echo "== Budget budget-$EQ : $BUDGET_AMOUNT \$ par mois, alertes à 20, 50 et 80 %"
START=$(date -u +%Y-%m-01)
END=$(date -u -d "$START +1 year" +%Y-%m-01)
notif() { printf '"Reel_%s":{"enabled":true,"operator":"GreaterThanOrEqualTo","threshold":%s,"thresholdType":"Actual","contactEmails":["%s"]}' "$1" "$1" "$ALERT_EMAIL"; }
BODY=$(printf '{"properties":{"category":"Cost","amount":%s,"timeGrain":"Monthly","timePeriod":{"startDate":"%sT00:00:00Z","endDate":"%sT00:00:00Z"},"notifications":{%s,%s,%s}}}' \
  "$BUDGET_AMOUNT" "$START" "$END" "$(notif 20)" "$(notif 50)" "$(notif 80)")
if ! az rest --method put \
     --url "https://management.azure.com$RG_ID/providers/Microsoft.Consumption/budgets/budget-$EQ?api-version=2023-05-01" \
     --body "$BODY" -o none; then
  echo "  Échec de la création par API : créez-le dans le portail (Gestion des coûts > Budgets > Ajouter),"
  echo "  étendue = $RG, montant $BUDGET_AMOUNT \$, alertes Réel 20 %, 50 %, 80 % vers $ALERT_EMAIL."
fi

# ---------------------------------------------------------------- Groupe d'actions (e-mail)
echo "== Groupe d'actions ag-$EQ -> $ALERT_EMAIL"
az monitor action-group create -g "$RG" -n "ag-$EQ" --short-name smartdoc \
  --action email equipe "$ALERT_EMAIL" --tags projet=dscc "equipe=$EQ" -o none
AG_ID=$(az monitor action-group show -g "$RG" -n "ag-$EQ" --query id -o tsv)

# ---------------------------------------------------------------- Alerte de journal (toutes les 15 min)
# Se déclenche dès qu'une requête HTTP de l'API ou des Functions renvoie un code >= 400 sur 15 min.
# Déclenchement volontaire pour la démo : voir infra/README.md (requête /predict invalide -> 422).
echo "== Alerte alert-$EQ-http-errors (évaluée toutes les 15 min)"
az monitor scheduled-query create -g "$RG" -n "alert-$EQ-http-errors" \
  --scopes "$AI_ID" \
  --description "SmartDoc : réponses HTTP en erreur (code >= 400) sur l'API ou les Functions" \
  --condition "count 'Erreurs' > 0" \
  --condition-query Erreurs="requests | where toint(resultCode) >= 400" \
  --evaluation-frequency 15m --window-size 15m --severity 2 \
  --action-groups "$AG_ID" --tags projet=dscc "equipe=$EQ" -o none

echo "Budget, groupe d'actions et alerte créés. Requêtes KQL du README : infra/kql/."
