#!/usr/bin/env bash
# Runs the full set of experiments in phases.
#
#   bash scripts/run_all.sh 1      # stage 1: three frozen FMs x settings P and R, all corruptions
#   bash scripts/run_all.sh 2      # ResNet1D baseline from scratch, 3 seeds (mCE reference)
#   bash scripts/run_all.sh 3      # stage 2: ECGFounder fine-tuning, 4 schemes x 3 seeds
#   bash scripts/run_all.sh 4      # optional: lambda sensitivity (0.1 and 1.0), seed 0
#   bash scripts/run_all.sh 5      # statistics, figures and tables
#   bash scripts/run_all.sh all    # phases 1, 2, 3 and 5
#
# Finished steps leave logs/<name>.done and are skipped when the script is run
# again. A failed step is recorded in logs/FAILED.txt and the next step still runs.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
PTBXL=${PTBXL:-$HOME/data/ptb-xl}
NSTDB=${NSTDB:-$HOME/data/physionet.org/files/nstdb/1.0.0}
HUBERT_LAYER=${HUBERT_LAYER:-3}     # selected on fold 9 with scripts/probe_layers.py
HUBERT_HF=${HUBERT_HF:-Edoardo-BS/hubert-ecg-base}
mkdir -p logs results runs

EF="--encoder ecgfounder --repo ECGFounder --ckpt ECGFounder/checkpoint/12_lead_ECGFounder.pth"
JP="--encoder jepa --repo ECG_JEPA --ckpt ECG_JEPA/weights/multiblock_epoch100.pth"
HB="--encoder hubert --hf $HUBERT_HF --hubert_layer $HUBERT_LAYER"
EFB="--backbone ecgfounder --repo ECGFounder --ckpt ECGFounder/checkpoint/12_lead_ECGFounder.pth"

step() {     # step <name> <command...>
  local name=$1; shift
  if [ -f "logs/$name.done" ]; then echo "[skip ] $name"; return 0; fi
  echo "[start] $name  $(date '+%F %T')"
  local t0=$SECONDS
  if "$@" > "logs/$name.log" 2>&1; then
    touch "logs/$name.done"
    echo "[done ] $name  $(( (SECONDS - t0) / 60 )) min"
  else
    echo "[FAIL ] $name  (see logs/$name.log)"
    echo "$name $(date '+%F %T')" >> logs/FAILED.txt
  fi
}

preflight() {
  python -c "import torch; assert torch.cuda.is_available(), 'no GPU found'; print('torch', torch.__version__)" || exit 1
  [ -f "$PTBXL/ptbxl_database.csv" ] || { echo "PTB-XL not found in $PTBXL"; exit 1; }
  [ -f "$NSTDB/bw.hea" ] || { echo "NSTDB not found in $NSTDB"; exit 1; }
}

phase1() {
  for S in P R; do
    step s1_ecgfounder_$S python scripts/run_benchmark.py --ptbxl $PTBXL --nstdb $NSTDB $EF --setting $S --matched_leads 1 --out results/ecgfounder_$S
    step s1_jepa_$S       python scripts/run_benchmark.py --ptbxl $PTBXL --nstdb $NSTDB $JP --setting $S --matched_leads 1 --out results/jepa_$S
    step s1_hubert_$S     python scripts/run_benchmark.py --ptbxl $PTBXL --nstdb $NSTDB $HB --setting $S --matched_leads 1 --out results/hubert_$S
  done
}

phase2() {
  for s in 0 1 2; do
    step base_train_s$s python scripts/train_ccft.py --ptbxl $PTBXL --nstdb $NSTDB --backbone baseline --mode clean --lr_head 1e-3 --epochs 40 --patience 8 --bs 64 --seed $s --out runs/baseline_clean_s$s
    step base_eval_s$s  python scripts/eval_finetuned.py --ptbxl $PTBXL --nstdb $NSTDB --backbone baseline --ckpt runs/baseline_clean_s$s/best.pt --name baseline_P_s$s --out results/baseline_P_s$s
  done
}

stage2_run() {   # stage2_run <mode> <lambda> <seed>
  local T=ecgfounder_$1_lam$2_s$3
  step s2_train_$T python scripts/train_ccft.py --ptbxl $PTBXL --nstdb $NSTDB $EFB --mode $1 --lam $2 --holdout em --bs 32 --seed $3 --out runs/$T
  step s2_eval_$T  python scripts/eval_finetuned.py --ptbxl $PTBXL --nstdb $NSTDB --backbone ecgfounder --repo ECGFounder --ckpt runs/$T/best.pt --name $T --out results/$T
}

phase3() {   # "clean" = plain FT, "aug" = augmentation, "ccft 0" = two-view, "ccft 0.5" = CCFT
  for s in 0 1 2; do
    for cfg in "clean 0.5" "aug 0.5" "ccft 0" "ccft 0.5"; do set -- $cfg; stage2_run $1 $2 $s; done
  done
}

phase4() {
  for lam in 0.1 1.0; do stage2_run ccft $lam 0; done
}

phase5() {
  step analyze python scripts/analyze.py --runs results/* --ref baseline_P --out results/summary
  step figures python scripts/make_figures.py --runs $(ls -d results/*/ | grep -v summary) --runs_train runs/* --ptbxl $PTBXL --nstdb $NSTDB --out figures
}

preflight
case "${1:-all}" in
  1) phase1 ;; 2) phase2 ;; 3) phase3 ;; 4) phase4 ;; 5) phase5 ;;
  all) phase1; phase2; phase3; phase5 ;;
  *) echo "usage: bash scripts/run_all.sh 1|2|3|4|5|all"; exit 1 ;;
esac
[ -f logs/FAILED.txt ] && { echo "Failed steps:"; cat logs/FAILED.txt; }
true
