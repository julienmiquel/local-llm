#!/usr/bin/env bash
# Téléchargement résilient des modèles complémentaires 64 Go (Packs A, B & C)
# Ordre croissant de taille : les pairs 7.8B et 12B sont disponibles immédiatement,
# suivis des deux grands MoE Qwen 3.6 35B-A3B et Qwen3-Coder-Next 80B-A3B.

set -u

MODELS=(
  "exaone3.5:7.8b"
  "mistral-nemo:12b"
  "qwen3.6:35b-a3b"
  "qwen3-coder-next:q4_K_M"
)

echo "=================================================================="
echo "[$(date -Iseconds)] Démarrage du téléchargement des packs 64 Go"
echo "Modèles prévus : ${MODELS[*]}"
echo "=================================================================="

FAILED=()

for model in "${MODELS[@]}"; do
  echo ""
  echo "------------------------------------------------------------------"
  echo "[$(date -Iseconds)] >>> Téléchargement de : $model"
  echo "------------------------------------------------------------------"
  success=0
  for attempt in $(seq 1 15); do
    echo "[$(date -Iseconds)] Tentative $attempt/15 pour $model..."
    if ollama pull "$model"; then
      echo "[$(date -Iseconds)] [OK] $model téléchargé avec succès."
      success=1
      break
    fi
    echo "[$(date -Iseconds)] [WARN] Coupure ou erreur sur $model, reprise dans 10s..."
    sleep 10
  done
  if [[ "$success" -ne 1 ]]; then
    echo "[$(date -Iseconds)] [ERREUR] Échec après 15 tentatives sur $model."
    FAILED+=("$model")
  fi
done

echo ""
echo "=================================================================="
echo "[$(date -Iseconds)] Fin de la file de téléchargement 64 Go"
ollama list
if [[ "${#FAILED[@]}" -gt 0 ]]; then
  echo "Modèles en échec : ${FAILED[*]}"
  exit 1
fi
echo "Tous les modèles des Packs A/B/C sont prêts !"
exit 0
