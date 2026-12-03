#!/usr/bin/env bash
# Étape 0 : choisir la région du projet (sujet, section 3.2).
# La région doit apparaître dans la liste 1 (autorisée par la stratégie de l'abonnement)
# ET dans la liste 2 (Flex Consumption disponible).
set -euo pipefail

echo "== Abonnement courant (doit être l'abonnement d'intégration)"
az account show --query "{nom:name, id:id, utilisateur:user.name}" -o table

echo "== 1. Régions autorisées par la stratégie de l'abonnement"
az policy assignment list --disable-scope-strict-match \
  --query "[?contains(displayName,'region') || contains(displayName,'location')].parameters" -o json

echo "== 2. Régions proposant Azure Functions Flex Consumption"
az functionapp list-flexconsumption-locations -o table

echo "== 3. Enregistrement des fournisseurs de ressources (une fois par abonnement)"
for p in Microsoft.Web Microsoft.App Microsoft.EventGrid Microsoft.DocumentDB \
         Microsoft.OperationalInsights Microsoft.Insights Microsoft.ManagedIdentity \
         Microsoft.Storage Microsoft.Consumption; do
  az provider register --namespace "$p" -o none
  echo "  $p : $(az provider show -n "$p" --query registrationState -o tsv)"
done

echo
echo "Choisissez une région présente dans les listes 1 et 2, puis renseignez LOC dans infra/config.env."
echo "Notez ce choix (et chaque échec éventuel) dans le journal de temps."
