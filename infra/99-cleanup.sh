#!/usr/bin/env bash
# Après la soutenance (au plus tard 48 h après, sinon -1 point) : tout supprimer et le prouver.
# Faire les captures d'écran des deux dernières commandes pour le rapport de coûts.
set -euo pipefail
source "$(dirname "$0")/config.env"

read -r -p "Supprimer définitivement le groupe $RG et toutes ses ressources ? Tapez $RG pour confirmer : " ANSWER
[ "$ANSWER" = "$RG" ] || { echo "Annulé."; exit 1; }

az group delete -n "$RG" --yes            # attend la fin de la suppression (plusieurs minutes)

# Cosmos DB et Log Analytics supprimés restent parfois en suppression réversible : rien à payer,
# mais on vérifie qu'aucun groupe créé automatiquement par la CLI ne subsiste.
echo "== Preuve 1 : az group exists"
az group exists -n "$RG"                  # doit afficher false
echo "== Preuve 2 : aucun groupe DefaultResourceGroup-* restant"
az group list -o table
