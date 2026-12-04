import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path

from .dataset import SciFactDataset
from .evaluation import METRIC_NAMES, evaluate_run, evaluation_qrels, write_evaluations
from .models import Split
from .runs import write_trec_run


DEFAULT_MU_VALUES = (10, 25, 50, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 5000, 10000)
SELECTION_METRIC = "nDCG@10"


def run_qld(dataset: SciFactDataset, index_dir: Path, output: Path, *,
            split: Split, mu: float, top_k: int = 100, judged_only: bool = False) -> Path:
    from .retrieval.qld import QLDRetriever

    queries = list(dataset.iter_queries(split))
    if judged_only:
        eligible = set(dataset.evaluation_query_ids(split))
        queries = [q for q in queries if q.query_id in eligible]

    with QLDRetriever(index_dir, dataset.abstracts, mu=mu) as retriever:
        results = {q.query_id: retriever.search(q.text, top_k=top_k) for q in queries}

    metadata = {
        "run_tag": "qld",
        "split": split,
        "top_k": top_k,
        "num_queries": len(queries),
        "judged_only": judged_only,
        "mu": mu,
        "pyserini_version": version("pyserini"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_trec_run(results, output, run_tag="qld", metadata=metadata)
    return Path(output)


def tune_qld(raw_dir: Path, index_dir: Path, output_dir: Path, *,
             mu_values=DEFAULT_MU_VALUES) -> dict:
    mus = sorted(set(float(mu) for mu in mu_values))
    if not mus or any(not math.isfinite(mu) or mu <= 0 for mu in mus):
        raise ValueError("Provide at least one finite, positive mu value.")

    dataset = SciFactDataset(raw_dir)
    qrels = evaluation_qrels(dataset, "train")
    if not qrels:
        raise ValueError("No judged train claims found.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    scores = []
    evaluations = []
    for mu in mus:
        mu_text = str(mu).removesuffix(".0")
        run_file = output_dir / "runs" / f"qld-mu-{mu_text}-train.trec"
        run_qld(dataset, index_dir, run_file, split="train", mu=mu,
                top_k=100, judged_only=True)
        evaluation = evaluate_run(run_file, qrels, "train")
        evaluations.append(evaluation)
        scores.append({"mu": mu, "num_claims": len(qrels), "depth": evaluation.depth,
                       **evaluation.summary})
        print(f"mu={mu:g}: {SELECTION_METRIC}={scores[-1][SELECTION_METRIC]:.6f}", flush=True)

    with (output_dir / "mu_scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["mu", "num_claims", "depth", *METRIC_NAMES])
        writer.writeheader()
        writer.writerows(scores)
    write_evaluations(evaluations, "train", output_dir)

    # Select using unrounded scores; prefer the smaller mu on an exact tie.
    best = max(scores, key=lambda row: (row[SELECTION_METRIC], -row["mu"]))
    selection = {
        "split": "train",
        "num_claims": len(qrels),
        "top_k": 100,
        "metric": SELECTION_METRIC,
        "tie_break": "smallest mu on an exact score tie",
        "mu_values": mus,
        "best_mu": best["mu"],
        "best_metrics": {name: best[name] for name in METRIC_NAMES},
        "pyserini_version": version("pyserini"),
        "ir_measures_version": version("ir_measures"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (output_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"Selected mu={best['mu']:g}. Results: {output_dir}")
    return selection
