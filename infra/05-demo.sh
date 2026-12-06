#!/usr/bin/env bash
# Démonstration de bout en bout sur Azure et preuves pour le README, la vidéo et la soutenance.
# À lancer depuis la racine du dépôt, connecté avec `az login`, après 01 à 04 et le déploiement :
#   bash infra/05-demo.sh              # valide, invalides, doublon, nouvelle version, KQL
#   bash infra/05-demo.sh --erreur     # en plus : message invalide -> poison queue
#   bash infra/05-demo.sh --alerte     # en plus : trois appels invalides à l'API pour déclencher l'alerte
#   bash infra/05-demo.sh --replicas   # seulement : liste des réplicas (scale-to-zero après ~5 min sans trafic)
# Il faut le rôle « Storage Blob Data Contributor » et « Storage Queue Data Contributor » sur le compte de
# stockage pour --auth-mode login (le rôle Owner ne donne pas l'accès aux données).
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${SMARTDOC_CONFIG:-infra/config.env}
if [ ! -r "$CONFIG" ]; then
  echo "Configuration introuvable : $CONFIG (voir infra/config.env.example)" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$CONFIG"

QUEUE=${QUEUE:-inference-requests}
DEMO=infra/demo
ERREUR=false
ALERTE=false
for argument in "$@"; do
  case $argument in
    --erreur) ERREUR=true ;;
    --alerte) ALERTE=true ;;
    --replicas) az containerapp replica list -n "$ACA" -g "$RG" -o table; exit 0 ;;
    *) echo "Option inconnue : $argument" >&2; exit 1 ;;
  esac
done

mkdir -p docs/preuves
OUT=$(mktemp -d "docs/preuves/$(date -u +%Y-%m-%d_%H%M%S)-XXXXXX")
PREFIX=demo-${OUT##*/}
log() { echo "== $*" | tee -a "$OUT/journal.txt"; }
FQDN=$(az containerapp show -n "$ACA" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)
API=https://$FQDN
RECENT=https://$(az functionapp show -n "$FUNC" -g "$RG" --query defaultHostName -o tsv)/api/recent
log "API $API, fonction recent $RECENT, préfixe des dépôts $PREFIX, preuves dans $OUT"

log "API : santé et versions (démarrage à froid possible si l'application est à 0 réplica)"
curl -fsS --max-time 120 "$API/health" | tee "$OUT/api_health.json"; echo
curl -fsS "$API/version" | tee "$OUT/api_version.json"; echo

upload() {  # upload <fichier de infra/demo> <nom dans input/>
  az storage blob upload --account-name "$ST" -c input -n "$2" -f "$DEMO/$1" \
    --auth-mode login --overwrite --query etag -o tsv --only-show-errors | tr -d '"'
}

download() {  # download <conteneur> <nom du blob> <nom local>
  az storage blob download --account-name "$ST" -c "$1" -n "$2" \
    -f "$OUT/$3" --auth-mode login -o none --only-show-errors
}

statut() {  # statut <nom du blob> [etag] : affiche "statut|nombre d'enregistrements"
  curl -fsS --max-time 30 "$RECENT" | python3 -c '
import json, sys
name, etag = sys.argv[1:]
items = [i for i in json.load(sys.stdin)["items"] if i["fileName"] == name]
matching = [i for i in items if not etag or i["etag"] == etag]
print((matching[0]["status"] if matching else "") + "|" + str(len(items)))' "$1" "${2:-}"
}

attendre() {  # attendre <nom du blob> <statut attendu> [secondes] [etag]
  local limite=$((SECONDS + ${3:-300})) courant
  while [ $SECONDS -lt $limite ]; do
    if ! courant=$(statut "$1" "${4:-}"); then
      sleep 10
      continue
    fi
    courant=${courant%%|*}
    if [ -n "$courant" ] && [ "$courant" != "processing" ]; then
      log "$1 : statut $courant (attendu $2) après $((SECONDS - DEPART)) s"
      [ "$courant" = "$2" ] && return 0 || return 1
    fi
    sleep 10
  done
  log "$1 : pas de résultat après ${3:-300} s"
  return 1
}

log "Dépôts valides (3 documents à la fois) et invalides (texte, image trop grande, PNG corrompu)"
DEPART=$SECONDS
FICHIERS=(facture_photocopie.png lettre_fax.png fiche_produit_abimee.jpg invalide.txt trop_grand.png corrompu.png)
ETAGS=()
for fichier in "${FICHIERS[@]}"; do
  etag=$(upload "$fichier" "$PREFIX/$fichier")
  [ -n "$etag" ] || { log "ETag absent après le dépôt de $fichier"; exit 1; }
  ETAGS+=("$etag")
done
for index in "${!FICHIERS[@]}"; do
  fichier=${FICHIERS[$index]}
  etag=${ETAGS[$index]}
  if [ "$index" -lt 3 ]; then
    attendre "$PREFIX/$fichier" "done" 600 "$etag"
    download output "$PREFIX/$fichier/$etag/restored.png" "$fichier.restored.png"
    download output "$PREFIX/$fichier/$etag/result.json" "$fichier.result.json"
  else
    attendre "$PREFIX/$fichier" "rejected" 300 "$etag"
    download rejected "$PREFIX/$fichier" "$fichier.rejected"
    download rejected "$PREFIX/$fichier.reason.json" "$fichier.reason.json"
  fi
done

log "Résultats : output/ (image restaurée et JSON) et rejected/ (copie et motif)"
az storage blob list --account-name "$ST" -c output --prefix "$PREFIX/" --auth-mode login \
  --query "[].name" -o tsv | tee "$OUT/output_blobs.txt"
az storage blob list --account-name "$ST" -c rejected --prefix "$PREFIX/" --auth-mode login \
  --query "[].name" -o tsv | tee "$OUT/rejected_blobs.txt"

log "Doublon : le même message (même nom, même ETag) est remis dans la file"
ETAG=${ETAGS[0]}
TAILLE=$(wc -c < "$DEMO/facture_photocopie.png" | tr -d ' ')
MESSAGE=$(printf '{"blob_name": "%s", "etag": "%s", "size_bytes": %s, "timestamp": "%s"}' \
  "$PREFIX/facture_photocopie.png" "$ETAG" "$TAILLE" "$(date -u +%Y-%m-%dT%H:%M:%S.000Z)")
echo "$MESSAGE" | tee "$OUT/doublon_message.json"
# Les messages des Functions sont encodés en base64 (encodage par défaut de l'extension de file).
enqueue() {
  az storage message put --account-name "$ST" -q "$QUEUE" --auth-mode login -o none --only-show-errors \
    --content "$(printf '%s' "$1" | base64 | tr -d '\n')"
}
enqueue "$MESSAGE"
DEADLINE=$((SECONDS + 360))
while :; do
  az monitor app-insights query --app "$AI" -g "$RG" \
    --analytics-query "traces | where message contains 'doublon ignoré $PREFIX/facture_photocopie.png (ETag $ETAG,' | project timestamp, message" \
    --query 'tables[0].rows' -o json > "$OUT/doublon_traces.json"
  if python3 -c 'import json, sys; sys.exit(not json.load(sys.stdin))' < "$OUT/doublon_traces.json"; then
    break
  fi
  if [ "$SECONDS" -ge "$DEADLINE" ]; then
    log "Trace du doublon absente après 360 s"
    exit 1
  fi
  sleep 15
done
if [ "$(statut "$PREFIX/facture_photocopie.png" "$ETAG")" != "done|1" ]; then
  log "Le premier ETag doit conserver un seul résultat done"
  exit 1
fi
log "Doublon ignoré par le worker pour $ETAG"

log "Nouvelle version : même nom, nouveau dépôt donc nouvel ETag, traitée comme un document distinct"
DEPART=$SECONDS
NEW_ETAG=$(upload facture_photocopie.png "$PREFIX/facture_photocopie.png")
if [ -z "$NEW_ETAG" ] || [ "$ETAG" = "$NEW_ETAG" ]; then
  log "Le nouveau dépôt doit avoir un nouvel ETag"
  exit 1
fi
attendre "$PREFIX/facture_photocopie.png" "done" 300 "$NEW_ETAG"
if [ "$(statut "$PREFIX/facture_photocopie.png" "$ETAG")" != "done|2" ]; then
  log "Les deux ETags doivent avoir un résultat distinct"
  exit 1
fi
for FILE in restored.png result.json; do
  download output "$PREFIX/facture_photocopie.png/$NEW_ETAG/$FILE" "nouvelle_version_$FILE"
done

if $ERREUR; then
  log "Envoi d'un message auquel il manque les champs attendus par le worker"
  MESSAGE=$(printf '{"demo":"%s"}' "$PREFIX")
  ENCODED=$(printf '%s' "$MESSAGE" | base64 | tr -d '\n')
  enqueue "$MESSAGE"
  DEADLINE=$((SECONDS + 600))
  while :; do
    az storage message peek --account-name "$ST" -q "$QUEUE-poison" --num-messages 32 --auth-mode login \
      --query "[?content=='$ENCODED']" --only-show-errors -o json > "$OUT/poison_queue.json"
    if python3 -c 'import json, sys; sys.exit(not json.load(sys.stdin))' < "$OUT/poison_queue.json"; then
      log "Message de cette démonstration retrouvé dans $QUEUE-poison"
      break
    fi
    if [ "$SECONDS" -ge "$DEADLINE" ]; then
      log "Message $PREFIX absent de $QUEUE-poison après 600 s"
      exit 1
    fi
    sleep 10
  done
fi

if $ALERTE; then
  log "Alerte : trois appels invalides à l'API (422), e-mail attendu sous 15 à 20 min"
  for _ in 1 2 3; do
    code=$(curl -sS --max-time 30 -o /dev/null -w "%{http_code}" -X POST "$API/predict" \
      -H "Content-Type: application/json" \
      -d '{"request_id":"alerte-demo","model":"ae","image_base64":"pas-une-image"}')
    log "Appel d'alerte : HTTP $code"
    [ "$code" = 422 ] || exit 1
  done
fi

log "Tableau de bord : GET /api/recent (les 20 derniers traitements)"
curl -fsS "$RECENT" | python3 -m json.tool | tee "$OUT/recent.json" > /dev/null
log "Métriques de l'API"
curl -fsS "$API/metrics" | tee "$OUT/api_metrics.json"; echo
echo "Tableau de bord : $(az storage account show -n "$ST" -g "$RG" --query primaryEndpoints.web -o tsv)" | tee -a "$OUT/journal.txt"

log "Requêtes KQL (Application Insights ; l'ingestion peut prendre quelques minutes)"
for requete in infra/kql/*.kql; do
  resultat="$OUT/kql_$(basename "$requete" .kql).json"
  az monitor app-insights query --app "$AI" -g "$RG" --offset 7d --analytics-query "$(cat "$requete")" \
    -o json > "$resultat"
  log "$requete -> $resultat"
done

log "Terminé. Relancer « bash infra/05-demo.sh --replicas » après ~5 min sans trafic pour le scale-to-zero."
