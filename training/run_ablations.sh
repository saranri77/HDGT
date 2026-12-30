#!/bin/bash
# Ablation runs, all 7 versions: one seed (0) per version, three seeds (0, 1, 2) for the full model,
# 9 runs one after the other. A run that fails does not stop the others; it is listed at the end.
#   bash run_ablations.sh 2>&1 | tee ablations.out
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

# Map information off everywhere it is used: encoder map nodes, decoder, refiner,
# goal predictor (map crop, reachability), ranker (map features, image)
MAP_OFF="--use_map_nodes False --decoder_map False --refiner_map False \
         --goal_map_crop False --goal_reach_prior False \
         --ranker_map False --ranker_image False"

# Your usual training settings, identical for every version (epochs, lr schedule, batch size, ...)
COMMON="--n_epoch 50"

# DDIM steps: 20 for the versions without the prior, 2 for the versions with it. test_sdd.py reads
# the number from the checkpoint
NO_PRIOR="--use_prior False --ddim_steps 20"
WITH_PRIOR="--use_prior True --ddim_steps 2"

# run <name> <flags>: train one version
DONE=()
FAILED=()
run() {
    local name=$1; shift
    if python train.py $COMMON --name "$name" "$@"; then DONE+=("$name"); else FAILED+=("$name"); fi
}

# v0, original hdgt: its own decoder (regression + classification heads) and loss, after the same encoder
# as every other version (the original's, with its two bugs fixed). --original_hdgt True switches every other module and all map
# information off by itself; switching the diffusion, ranker, goal predictor, prior and map off one by
# one gives the same run
run original_hdgt $MAP_OFF --seed 0 --original_hdgt True

# diffusion only
run diffusion_only $MAP_OFF --seed 0 $NO_PRIOR --use_goal_predictor False --use_ranker False

# diffusion + ranker
run diffusion_PLUS_ranker $MAP_OFF --seed 0 $NO_PRIOR --use_goal_predictor False

# goal predictor + diffusion + ranker
run goal_predictor_PLUS_diffusion_PLUS_ranker $MAP_OFF --seed 0 $NO_PRIOR

# diffusion + ranker + prior
run diffusion_PLUS_ranker_PLUS_prior $MAP_OFF --seed 0 $WITH_PRIOR --use_goal_predictor False

# diffusion + ranker + prior + goal predictor
run diffusion_PLUS_ranker_PLUS_prior_PLUS_goal_predictor $MAP_OFF --seed 0 $WITH_PRIOR

# diffusion + ranker + goal predictor + prior + map information (full model), three seeds
for SEED in 0 1 2; do
    run diffusion_PLUS_ranker_PLUS_goal_predictor_PLUS_prior_PLUS_map_information_seed$SEED \
        --seed $SEED $WITH_PRIOR
done

echo "Finished: ${#DONE[@]} of $((${#DONE[@]} + ${#FAILED[@]})) runs"
if [ ${#FAILED[@]} -gt 0 ]; then
    printf 'FAILED: %s\n' "${FAILED[@]}"
    exit 1
fi
