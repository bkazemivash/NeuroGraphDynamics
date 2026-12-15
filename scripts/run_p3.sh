#!/bin/bash
# =============================================================================
# Project 3 — every training run reported in the paper, one command per run.
# Run names match the existing checkpoints under $NGD_CKPT_DIR.
#
# Within a section runs are sequential; run sections in parallel on different
# GPUs once their inputs exist.
# =============================================================================
set -euo pipefail

: "${NGD_PROJECT_DIR:?source .env first: set -a; source .env; set +a}"
: "${NGD_CKPT_DIR:?source .env first: set -a; source .env; set +a}"
cd "$NGD_PROJECT_DIR"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU:-1}"

YA=config/config_p3_ya.yaml
AG=config/config_p3_aging.yaml
C=$NGD_CKPT_DIR
DATA=${NGD_DATA_DIR:-data}

run() {                                       # run <config> <args...>
    echo "+ train_staged.py -c $*"
    [[ "${DRY:-0}" == 1 ]] || python scripts/train_staged.py -c "$@"
}
sim() {                                       # sim <args...>
    echo "+ p3_simulate.py $*"
    [[ "${DRY:-0}" == 1 ]] || python scripts/p3_simulate.py "$@"
}


stage0() {
    run $YA --stage 0 -t $DATA/ya_train_set_v2.parquet
    run $YA --stage cache --test $DATA/ya_test_set_v2.parquet
}


stage1() {
    for s in 0 1 2 3 4; do
        run $YA --stage 1 --base-class ALL --seed $s           # P3_S1_YA_baseALL_s{s}
        run $YA --stage 1 --seed $s                            # P3_S1_YA_s{s} (rest base)
    done
}


main() {
    for s in 0 1 2; do
        run $YA --stage 2 --intrinsic $C/P3_S1_YA_baseALL_s0/best.pt \
            --suffix onALL_add --seed $s                       # P3_S2_YA_onALL_add_s{s}
    done
}


rival() {
    for s in 0 1; do
        run $YA --stage rival --suffix cls01 --seed $s         # P3_RIVAL_YA_cls01_s{s}
    done
}


ablation_cls() {
    for s in 0 1; do                                           # λ_cls 0 on both
        run $YA --stage 2 --intrinsic $C/P3_S1_YA_baseALL_s0/best.pt \
            --set STAGE2.TRAIN.lambda_cls=0.0 --suffix onALL_add_gen --seed $s
        run $YA --stage rival --set RIVAL.TRAIN.lambda_cls=0.0 --suffix gen --seed $s
    done
    for s in 0 1 2; do                                         # λ_cls 1 rival (Paper 2 objective)
        run $YA --stage rival --seed $s \
            --set RIVAL.TRAIN.lambda_cls=1.0 RIVAL.TRAIN.epochs=150 RIVAL.TRAIN.batch_size=16
    done
}


restbase() {
    R=$C/P3_S1_YA_s0/best.pt
    run $YA --stage 2 --intrinsic $R --suffix additive
    run $YA --stage 2 --intrinsic $R --suffix dyn_add  --set STAGE2.MODEL.dynamic_input=True STAGE2.MODEL.kl_mode=path
    run $YA --stage 2 --intrinsic $R --suffix dyn_film --set STAGE2.MODEL.modulation=film STAGE2.MODEL.dynamic_input=True STAGE2.MODEL.kl_mode=path
    run $YA --stage 2 --intrinsic $R --suffix path_add --set STAGE2.MODEL.kl_mode=path
    run $YA --stage 2 --intrinsic $R --suffix m16      --set STAGE2.MODEL.modulation=coupling STAGE2.MODEL.m=16
    run $YA --stage 2 --intrinsic $R --suffix beta0    --set STAGE2.MODEL.modulation=coupling STAGE2.TRAIN.beta=0.0
    for f in additive:add both:both film:film gain_add:gain_add coupling:coup gain:gain; do
        run $YA --stage 2 --intrinsic $R --suffix oracle_${f#*:} \
            --set STAGE2.MODEL.encoder=label STAGE2.MODEL.modulation=${f%%:*}
    done
}


sweeps() {
    A=$C/P3_S1_YA_baseALL_s0/best.pt
    for m in 2 4 16; do
        run $YA --stage 2 --intrinsic $A --suffix onALL_add_m$m --set STAGE2.MODEL.m=$m
    done
    run $YA --stage 2 --intrinsic $A --suffix onALL_coup  --set STAGE2.MODEL.modulation=coupling
    run $YA --stage 2 --intrinsic $A --suffix onALL_both  --set STAGE2.MODEL.modulation=both
    for s in 0 1 2; do
        run $YA --stage 2 --intrinsic $A --suffix onALL_add_gru --set STAGE2.MODEL.encoder=gru --seed $s
    done
    run $YA --stage 2 --intrinsic $A --suffix onALL_add_point --set STAGE2.MODEL.encoder=pointwise
    run $YA --stage 2 --intrinsic $A --suffix onALL_add_beta0 --set STAGE2.TRAIN.beta=0.0
    for i in 1 2; do
        run $YA --stage 2 --intrinsic $C/P3_S1_YA_baseALL_s$i/best.pt --suffix onALL_add_intr$i
    done
}


swap() {
    for b in REST EMOTION GAMBLING LANGUAGE MOTOR RELATIONAL SOCIAL WM; do
        run $YA --stage 1 --base-class $b --crop 147           # P3_S1_YA_base{b}_crop147c0_s0
        run $YA --stage 2 --intrinsic $C/P3_S1_YA_base${b}_crop147c0_s0/best.pt --suffix swap_$b
    done
    run $YA --stage 1 --base-class ALL --crop 147 --max-runs-per-class 78
    run $YA --stage 2 --intrinsic $C/P3_S1_YA_baseALL_crop147c0_n78_s0/best.pt --suffix swap_ALLmatched
}


transfer() {
    for t in WM RELATIONAL MOTOR; do
        run $YA --stage 1 --base-class ALL --exclude-class $t  # P3_S1_YA_baseALL_no{t}_s0
        run $YA --stage 2 --intrinsic $C/P3_S1_YA_baseALL_no${t}_s0/best.pt --exclude-class $t
        run $YA --stage transfer --from $C/P3_S2_YA_no${t}_s0/best.pt
    done
}


baselines() {
    for k in gru transformer linear; do
        run $YA --stage baseline --set BASELINE.MODEL.kind=$k  # P3_BASE_YA_{k}_s0
        run $YA --stage baseline --set BASELINE.MODEL.kind=$k "STAGE1.DYN.lags=[3,10,30,60]" \
            --suffix ${k}_lag60
    done
}


sim_data() {
    F=$C/P3_S1_YA_baseALL_s0/best.pt; L=$C/P3_S0_YA/cache
    sim --intrinsic $F --like-cache $L --scenario shared   --m-true 4 --cost 0   --out $C/P3_SIM_noinput/cache
    sim --intrinsic $F --like-cache $L --scenario shared   --m-true 4 --cost 0.03 --out $C/P3_SIM_shared/cache
    sim --intrinsic $F --like-cache $L --scenario shared   --m-true 4 --cost 0.1  --out $C/P3_SIM_shared_c01/cache
    sim --intrinsic $F --like-cache $L --scenario shared   --m-true 4 --cost 0.3  --out $C/P3_SIM_shared_c03/cache
    sim --intrinsic $F --like-cache $L --scenario shared   --m-true 4 --cost 1.0  --out $C/P3_SIM_shared_c10/cache
    sim --intrinsic $F --like-cache $L --scenario shared   --m-true 4 --cost 3.0  --out $C/P3_SIM_shared_c30/cache
    for c in 03:0.3 10:1.0 30:3.0; do
        sim --intrinsic $F --like-cache $L --scenario shared --m-true 4 --cost ${c#*:} --zero-mean \
            --out $C/P3_SIM_zm${c%%:*}/cache
    done
    sim --intrinsic $F --like-cache $L --scenario specific --out $C/P3_SIM_specific/cache
}


sim_runs() {
    for n in noinput:noinput shared:simshared shared_c01:simc01 shared_c03:simc03 shared_c10:simc10 \
             shared_c30:simc30 zm03:zm03 zm10:zm10 zm30:zm30 specific:simspecific; do
        d=${n%%:*}; t=${n#*:}
        run $YA --stage 1 --base-class ALL --cache $C/P3_SIM_$d/cache --suffix $t
        run $YA --stage 2 --intrinsic $C/P3_S1_YA_${t}_s0/best.pt --suffix $t
    done
    for d in shared specific; do                               # state-specific control and shared scenario
        run $YA --stage rival --cache $C/P3_SIM_$d/cache --suffix sim$d
    done
    for c in c03 c10 c30; do                                   # true system given (f* frozen)
        run $YA --stage 2 --intrinsic $C/P3_S1_YA_baseALL_s0/best.pt \
            --cache $C/P3_SIM_shared_$c/cache --suffix trueA_$c
    done
    for t in simshared simc03 simc10 simc30; do                # Stage 3 (not adopted), β 1 and 0.3
        run $YA --stage joint --from $C/P3_S2_YA_${t}_s0/best.pt --suffix P3_S2_YA_${t}_b10
        run $YA --stage joint --from $C/P3_S2_YA_${t}_s0/best.pt --suffix P3_S2_YA_${t}_b03 \
            --set JOINT.TRAIN.beta=0.3
    done
}


aging() {
    run $AG --stage 0 -t $DATA/aging_train_set_v2.parquet
    run $AG --stage cache --test $DATA/aging_test_set_v2.parquet
    run $AG --stage 1 --base-class ALL                         # P3_S1_AG_baseALL_s0
    run $AG --stage 1                                          # P3_S1_AG_s0 (rest base)
    A=$C/P3_S1_AG_baseALL_s0/best.pt
    run $AG --stage 2 --intrinsic $A --suffix onALL_add        # main
    run $AG --stage 2 --intrinsic $A --suffix onALL_coup --set STAGE2.MODEL.modulation=coupling
    run $AG --stage 2 --intrinsic $A --suffix onALL_add_gen --set STAGE2.TRAIN.lambda_cls=0.0
    run $AG --stage 2 --intrinsic $C/P3_S1_AG_s0/best.pt --suffix restadd
    run $AG --stage rival --suffix cls01                       # headline rival
    run $AG --stage rival --set RIVAL.TRAIN.lambda_cls=0.0 --suffix gen
    run $AG --stage rival --set RIVAL.TRAIN.lambda_cls=1.0 RIVAL.TRAIN.epochs=150 RIVAL.TRAIN.batch_size=16
}

[[ $# -ge 1 ]] || { sed -n '2,17p' "$0"; exit 1; }
for sec in "$@"; do
    case $sec in
        ya)  for f in stage0 stage1 main rival ablation_cls restbase sweeps swap transfer baselines; do $f; done ;;
        sim) sim_data; sim_runs ;;
        all) for f in stage0 stage1 main rival ablation_cls restbase sweeps swap transfer baselines \
                      sim_data sim_runs aging; do $f; done ;;
        stage0|stage1|main|rival|ablation_cls|restbase|sweeps|swap|transfer|baselines|sim_data|sim_runs|aging) $sec ;;
        *) echo "Unknown section: $sec"; exit 1 ;;
    esac
done
