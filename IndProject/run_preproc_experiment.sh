#!/bin/bash
# Compare the baseline and the improved solver (m = 2n). Each solver has its own
# parameter sets; the sets are paired by n (and D, in the output folder name).
#
# usage: ./run_preproc_experiment.sh [--reps=N] [--warmup=N] [--preproc-only] [--parse-only]
#   --preproc-only   stop before the search (--mode=extsub, output to /dev/null);
#                    needed when the search is too long, e.g. d=2 with k=18/19
#
# Run from the root of the improved repository (needs bin/analyze_runs.py).
# Per n and D, in logs/n-<n>_D-<D>/ ; the label holds the solver, k and d:
#   baseline_k<k>_times.csv / improved_k<k>_d<d>_times.csv   phase times (--time_csv)
#   <label>_run_<i>.txt    --verbose log: rows, columns, polynomials, VmHWM, search, ...
# logs/env.txt             commits and hardware;  logs/results_*  output of the analysis
#
# environment overrides: BASELINE_DIR, CHALLENGE_FMT (printf format, one %d for n), SEED

set -euo pipefail

# "n D k kf_var sub_fvar"
baseline_param_sets=(
    "40 4 18 8 4"
    "45 4 18 8 4"
    "50 4 19 10 10"
    "55 4 19 12 12"
)
# "n D k d"
experiment_param_sets=(
    "40 4 25 2"
    "45 4 27 2"
    "50 4 28 2"
    "55 4 29 2"
)
reps=3
preproc_only=0
warmup=0
parse_only=0
extra_args=()

baseline_dir=${BASELINE_DIR:-/home/joshua/github/post-quantum-cryptography-26/IndProject/mqsolver-baseline}
challenge_fmt=${CHALLENGE_FMT:-/home/joshua/github/post-quantum-cryptography-26/IndProject/challenges/challenge-1-%d-0}
seed=${SEED:-0x6a381fbb}

for arg in "$@"; do
    case "$arg" in
        (--reps=*) reps="${arg#--reps=}" ;;
        (--warmup=*) warmup="${arg#--warmup=}" ;;
        (--parse-only) parse_only=1 ;;
        (--preproc-only) preproc_only=1 ;;
        (*) extra_args+=("$arg") ;;
    esac
done

root=$(pwd)
baseline_dir=$(cd "$baseline_dir" && pwd)
# mkdir -p logs

build_once_baseline() {   # build_once <src_dir> <build_dir> <k>   (KEEP_VAR_NUM is compile-time)
    local src=$1 bld=$2 k=$3
    if [ -x "$bld/mqsolver" ]; then return; fi
    rm -rf "$bld"; mkdir -p "$bld"
    ( cd "$bld" && cmake -DKEEP_VAR_NUM="$k" -DVARIANT="baseline" "$src" > cmake.log && make > make.log 2>&1 )
}

build_once_variant() {   # build_once <src_dir> <build_dir> <k>   (KEEP_VAR_NUM is compile-time)
    local src=$1 bld=$2 k=$3 variant=$4
    if [ -x "$bld/mqsolver" ]; then return; fi
    rm -rf "$bld"; mkdir -p "$bld"
    ( cd "$bld" && cmake -DKEEP_VAR_NUM="$k" -DVARIANT="$variant" -DCMAKE_CUDA_FLAGS="-DDSG_THREADS=256" "$src" > cmake.log && make > make.log 2>&1 )
}

# parameter set of a given n and D from an array: find_set <n> <D> <array name>
find_set() {
    local -n arr=$3
    local s
    for s in "${arr[@]}"; do
        read -r sn sd _ <<< "$s"
        if [ "$sn" = "$1" ] && [ "$sd" = "$2" ]; then echo "$s"; return; fi
    done
}

# every distinct "n D" of both lists, in order of appearance
mapfile -t pairs < <(for s in "${baseline_param_sets[@]}" "${experiment_param_sets[@]}"; do
                         read -r a b _ <<< "$s"; echo "$a $b"; done | awk '!seen[$0]++')

# if [ "$parse_only" -eq 0 ]; then
# for pair in "${pairs[@]}"; do
#     read -r n degree <<< "$pair"

#     challenge=$(printf "$challenge_fmt" "$n")
#     if [ ! -f "$challenge" ]; then
#         echo "n=$n: challenge $challenge not found, skipping"
#         continue
#     fi
#     logdir="logs/n-${n}_D-${degree}"
#     mkdir -p "$logdir"

#     # one entry per solver: label, binary, solver arguments (missing set = solver not run)
#     labels=(); bins=(); args=()
#     bset=$(find_set "$n" "$degree" baseline_param_sets)
#     if [ -n "$bset" ]; then
#         read -r _ _ k kf_var sub_fvar <<< "$bset"
#         build_once_baseline "$baseline_dir" "$baseline_dir/build-k${k}" "$k"
#         labels+=("baseline_k${k}"); bins+=("$baseline_dir/build-k${k}/mqsolver")
#         args+=("--keep_var=$k --kf_var=$kf_var --sub_fvar=$sub_fvar")
#     fi
#     eset=$(find_set "$n" "$degree" experiment_param_sets)
#     if [ -n "$eset" ]; then
#         read -r _ _ k d <<< "$eset"
#         build_once_variant "$root" "$root/build-k${k}" "$k" "block-lanczos"
#         labels+=("improved_k${k}_d${d}"); bins+=("$root/build-k${k}/mqsolver")
#         args+=("--keep_var=$k --sub_deg=$d")
#     fi
#     echo "=== n=$n  D=$degree: ${labels[*]} ==="

#     common=(--algorithm=crossbred --challenge="$challenge" --macaulay_deg="$degree"
#             --verbose --mac_stats --seed "$seed")
#     if [ "$preproc_only" -eq 1 ]; then common+=(--mode=extsub --mq_ext_file=/dev/null); fi

#     for label in "${labels[@]}"; do rm -f "$logdir/${label}_times.csv"; done
#     # repetitions outermost: the solvers alternate, so slow drift affects both alike
#     for ((i = 1; i <= reps + warmup; i++)); do
#         for j in "${!labels[@]}"; do
#             label=${labels[$j]}
#             echo "run $i/$((reps + warmup))  $label$([ "$i" -le "$warmup" ] && echo ' (warm-up)')"
#             log="$logdir/${label}_run_${i}.txt"
#             rc=0
#             # shellcheck disable=SC2086   # the argument string is split on purpose
#             "${bins[$j]}" "${common[@]}" ${args[$j]} --time_csv="$logdir/${label}_times.csv" \
#                 ${extra_args[@]+"${extra_args[@]}"} > "$log" 2>&1 || rc=$?
#             echo "[exit] $rc" >> "$log"
#             if [ "$rc" -ne 0 ]; then echo "  [!] $label run $i exited with $rc"; fi
#         done
#     done
# done
# fi

python3 -I "$root/bin/analyse_runs.py" logs --warmup "$warmup" --stripes --latex logs/results_table.tex | tee logs/preproc_summary.txt