#!/usr/bin/env bash
set -euo pipefail

cli() { python3 -m scifact_search.cli "$@"; }
SKIP_BM25=${SKIP_BM25:-0}

cli prepare

if [ "$SKIP_BM25" = 0 ]; then
  cli index-bm25 --reuse-existing
fi

for model in minilm bge-small bge-base e5-base pubmedbert; do
  cli index-dense --model "$model" --device cpu
  for split in train dev; do
    cli run-dense --model "$model" --split "$split" --device cpu
  done
done

bm25_train=""
bm25_dev=""
if [ "$SKIP_BM25" = 0 ]; then
  for split in train dev; do
    cli run-bm25 --split "$split" --k1 1.5 --b 0.5
  done
  bm25_train=runs/bm25-train.trec
  bm25_dev=runs/bm25-dev.trec
fi
cli evaluate --split train --runs $bm25_train \
  runs/dense-{bge-base,bge-small,e5-base,pubmedbert,minilm}-train.trec
cli evaluate --split dev --runs $bm25_dev runs/dense-bge-base-dev.trec

for split in train dev; do
  cli label-claims --split "$split"
done

for model in bge-base bge-small; do
  for mode in long all; do
    for window in 3 5; do
      cli run-dense-split --model "$model" --split train --mode "$mode" --window "$window" \
        --device cpu
    done
  done
  cli run-dense-split --model "$model" --split train --mode long-head --window 3 --device cpu
  for mode in long-head long all; do
    cli run-dense-split --model "$model" --split dev --mode "$mode" --window 3 --device cpu
  done

  cli evaluate --split train --output-dir "results/long-abstracts/$model-train" \
    --runs runs/dense-"$model"-train.trec \
    runs/dense-"$model"-{long-w3,long-w5,all-w3,all-w5,long-head-w3}-train.trec
  cli evaluate --split dev --output-dir "results/long-abstracts/$model-dev" \
    --runs runs/dense-"$model"-{dev,long-head-w3-dev,long-w3-dev,all-w3-dev}.trec
  for split in train dev; do
    cli compare-long-abstracts --split "$split" --baseline "runs/dense-$model-$split.trec" \
      --runs runs/dense-"$model"-{long-head,long,all}-w3-"$split".trec
    cli compare-long-abstracts --split "$split" \
      --baseline "runs/dense-$model-long-head-w3-$split.trec" \
      --runs "runs/dense-$model-long-w3-$split.trec"
  done
done

for model in bge-base-noprefix e5-base-noqueryprefix e5-base-noprefix; do
  cli index-dense --model "$model" --device cpu
  for split in train dev; do
    cli run-dense --model "$model" --split "$split" --device cpu
  done
done
for split in train dev; do
  cli evaluate --split "$split" --output-dir results/label-check --runs \
    runs/dense-{bge-base,bge-base-noprefix,e5-base,e5-base-noqueryprefix,e5-base-noprefix}-"$split".trec
done

cli sample-claim-labels --split dev
