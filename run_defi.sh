#!/bin/bash
source /home/mas/.gemini_env
eval "$(/opt/anaconda3_py310/bin/conda shell.bash hook)"
conda activate base

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NODE_OPTIONS="--dns-result-order=ipv4first"

cd /home/mas/Bureau/defi_ia || exit 1

exec 9>/tmp/defi_ia_agent.lock
if ! flock -n 9; then
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') : run déjà en cours, ignoré ===" >> agent_execution.log
  exit 0
fi

log() {
  echo "$1" | tee -a agent_execution.log >> last_run.log
}

: > last_run.log
: > train_live.log
log "=== $(date '+%Y-%m-%d %H:%M:%S') ==="

if ! git diff --quiet starter.py; then
  log "ERREUR : starter.py a déjà des modifications non commitées, arrêt."
  exit 1
fi

rm -f pending_hypothesis.txt submission_candidate.zip best_model_candidate.pt

BEST_DICE=$(python - << 'PY'
import re
best = 0.0
try:
    with open("results.log", "r", encoding="utf-8") as f:
        for line in f:
            if "GARD" in line:
                m = re.search(r"VAL_DICE=([0-9]*\.?[0-9]+)", line)
                if m:
                    best = max(best, float(m.group(1)))
except FileNotFoundError:
    pass
print(f"{best:.6f}")
PY
)
log "Meilleur VAL_DICE actuel (results.log) : $BEST_DICE"

MODELS=(
  "gemini-3-flash-preview"
  "gemini-2.5-pro"
  "gemini-3.5-flash-lite"
  "gemini-3.1-pro-preview-customtools"
  "gemini-3.8-flash"
)

MODEL_OK=0
for model in "${MODELS[@]}"; do
  log "--- Phase 1 : $model ($(date '+%H:%M:%S')) ---"
  timeout 300 env GEMINI_CLI_TRUST_WORKSPACE=true gemini -m "$model" -p "$(cat prompt.txt)" --yolo < /dev/null > /tmp/gemini_phase1.log 2>&1
  EXIT_CODE=$?
  cat /tmp/gemini_phase1.log >> last_run.log
  cat /tmp/gemini_phase1.log >> agent_execution.log

  if [ "$EXIT_CODE" -eq 0 ] && ! git diff --quiet starter.py; then
    log "Phase 1 OK avec $model ($(date '+%H:%M:%S'))."
    MODEL_OK=1
    break
  fi

  if [ "$EXIT_CODE" -eq 0 ]; then
    log "$model terminé sans modifier starter.py, arrêt."
    break
  fi

  if ! git diff --quiet starter.py; then
    git diff starter.py > last_failed_diff.patch
    git checkout -- starter.py
    rm -f pending_hypothesis.txt
    log "ATTENTION : $model a échoué (code $EXIT_CODE) après édition ; diff sauvegardé dans last_failed_diff.patch et rollback effectué."
    break
  fi

  if [ "$EXIT_CODE" -eq 124 ]; then
    log "$model timeout (300s), passage au suivant."
  elif grep -qE "503|high demand|UNAVAILABLE|429|quota|exhausted|404|not found|NOT_FOUND|fetch failed" /tmp/gemini_phase1.log; then
    log "$model indisponible (code $EXIT_CODE), passage au suivant."
  else
    log "Échec non lié à la dispo API avec $model (code $EXIT_CODE), arrêt."
    break
  fi
  sleep 5
done

if [ "$MODEL_OK" -ne 1 ]; then
  log "=== Arrêt : Phase 1 non validée ==="
  exit 1
fi

HYP="modification automatique (note absente)"
if [ -s pending_hypothesis.txt ]; then
  HYP=$(tr '\n' ' ' < pending_hypothesis.txt | sed 's/|/\//g; s/  */ /g; s/^ *//; s/ *$//' | cut -c1-140)
fi

: > train_live.log
log "--- Phase 2 : entraînement lancé ($(date '+%H:%M:%S')) | $HYP ---"
timeout 4200 python -u starter.py > train_live.log 2>&1
TRAIN_CODE=$?
log "--- Phase 2 terminée (code $TRAIN_CODE, $(date '+%H:%M:%S')) ---"

METRICS=$(python - << 'PY'
import re, statistics

try:
    with open("train_live.log", "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
except FileNotFoundError:
    text = ""

parts = []
times = []
ep_matches = []
for line in text.splitlines():
    m_ep = re.search(r"[éèe]poque\s+([0-9]+)/[0-9]+.*?Dice val=([0-9]*\.?[0-9]+)", line)
    if m_ep:
        ep_matches.append((m_ep.group(1), float(m_ep.group(2))))
        m_t = re.search(r"\(([0-9]+(?:\.[0-9]+)?)s\)", line)
        if m_t:
            times.append(float(m_t.group(1)))

if times:
    ref = times[1:] if len(times) >= 2 else times
    parts.append(f"{round(statistics.median(ref))}s/ep")

vrams = [int(x) for x in re.findall(r"VRAM(?:\s*max)?\s*[=:]\s*([0-9]+)(?:\.[0-9]+)?\s*Mo", text)]
if vrams:
    peak, steady = max(vrams), vrams[-1]
    parts.append(f"VRAM {steady} Mo (pic {peak} Mo)" if peak > steady else f"VRAM {peak} Mo")

m_params = re.search(r"Param[èe]tres?\s*:\s*([0-9][0-9, ]*)", text)
if m_params:
    n_p = int(re.sub(r"[^0-9]", "", m_params.group(1)))
    parts.append(f"{round(n_p / 1000)}k params" if n_p >= 1000 else f"{n_p} params")

if ep_matches:
    best_ep, _ = max(ep_matches, key=lambda pair: pair[1])
    last_ep = ep_matches[-1][0]
    parts.append(f"best ep{best_ep}/{last_ep}")

if "Arrêt anticipé" in text:
    parts.append("arrêt anticipé")

print(", ".join(parts).replace("|", "/"))
PY
)
[ -n "$METRICS" ] && log "Métriques : $METRICS"

VAL_DICE=$(grep -oE "VAL_DICE:[[:space:]]*[0-9]*\.?[0-9]+" train_live.log | tail -n 1 | grep -oE "[0-9]*\.?[0-9]+")
TODAY=$(date '+%Y-%m-%d')

if [ "$TRAIN_CODE" -eq 0 ] && [ -n "$VAL_DICE" ] && [ -f submission_candidate.zip ]; then
  IS_BETTER=$(python -c "print(1 if float('$VAL_DICE') > float('$BEST_DICE') else 0)")
  if [ "$IS_BETTER" -eq 1 ]; then
    mv submission_candidate.zip submission.zip
    [ -f best_model_candidate.pt ] && mv best_model_candidate.pt best_model.pt
    echo "$TODAY | $HYP | VAL_DICE=$VAL_DICE | GARDÉ | prev_best=$BEST_DICE${METRICS:+, $METRICS}" >> results.log
    git add starter.py results.log
    git commit -m "amélioration: VAL_DICE $VAL_DICE" >> agent_execution.log 2>&1
    log "=== NOUVEAU RECORD : $VAL_DICE (ancien : $BEST_DICE) ==="
  else
    rm -f submission_candidate.zip best_model_candidate.pt
    echo "$TODAY | $HYP | VAL_DICE=$VAL_DICE | ANNULÉ | best=$BEST_DICE${METRICS:+, $METRICS}" >> results.log
    git checkout -- starter.py
    log "=== Non retenu : $VAL_DICE <= $BEST_DICE ==="
  fi
else
  rm -f submission_candidate.zip best_model_candidate.pt
  ERR_NOTE="code=$TRAIN_CODE"
  [ "$TRAIN_CODE" -eq 124 ] && ERR_NOTE="TIMEOUT 4200s"
  echo "$TODAY | $HYP | VAL_DICE=${VAL_DICE:-NA} | ANNULÉ | échec ($ERR_NOTE)${METRICS:+, $METRICS}" >> results.log
  git diff starter.py > last_failed_diff.patch
  git checkout -- starter.py
  log "=== Échec entraînement ($ERR_NOTE, VAL_DICE=${VAL_DICE:-NA}), diff sauvé dans last_failed_diff.patch ==="
fi

rm -f pending_hypothesis.txt
