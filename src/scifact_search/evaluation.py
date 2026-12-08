import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import ir_measures
from ir_measures import AP, P, R, nDCG

from .dataset import SciFactDataset
from .models import Split

METRICS = (nDCG @ 10, AP @ 10, R @ 10, P @ 10, R @ 100)
METRIC_NAMES = tuple(str(m) for m in METRICS)
REQUIRED_DEPTH = 100


@dataclass(frozen=True, slots=True)
class RunEvaluation:
    run_name: str
    depth: int
    per_claim: Mapping[str, Mapping[str, float]]

    @property
    def summary(self) -> dict[str, float]:
        return {name: fmean(s[name] for s in self.per_claim.values()) for name in METRIC_NAMES}


def evaluation_qrels(dataset: SciFactDataset, split: Split) -> dict[str, dict[str, int]]:
    return {query_id: dict(docs) for query_id, docs in dataset.qrels(split).items() if docs}


def read_run(run_file: Path) -> dict[str, dict[str, float]]:
    run: dict[str, dict[str, float]] = {}
    for doc in ir_measures.read_trec_run(str(run_file)):
        run.setdefault(doc.query_id, {})[doc.doc_id] = doc.score
    return run


def _check_split(run_file: Path, split: Split) -> None:
    sidecar = run_file.with_name(run_file.name + ".json")
    if sidecar.is_file():
        run_split = json.loads(sidecar.read_text(encoding="utf-8")).get("split")
        if run_split is not None and run_split != split:
            raise ValueError(f"{run_file} was made for split {run_split!r}, not {split!r}.")


def evaluate_run(
    run_file: Path, qrels: Mapping[str, Mapping[str, int]], split: Split
) -> RunEvaluation:
    run_file = Path(run_file)
    _check_split(run_file, split)
    run = read_run(run_file)
    if not run.keys() & qrels.keys():
        raise ValueError(f"{run_file} has no results for any judged {split} claim.")

    per_claim = {query_id: dict.fromkeys(METRIC_NAMES, 0.0) for query_id in qrels}
    for metric in ir_measures.iter_calc(METRICS, qrels, run):
        per_claim[metric.query_id][str(metric.measure)] = metric.value

    depth = min(len(run.get(query_id, ())) for query_id in qrels)
    return RunEvaluation(run_file.name.removesuffix(".trec"), depth, per_claim)


def write_evaluations(
    evaluations: Sequence[RunEvaluation], split: Split, output_dir: Path
) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_file = output_dir / f"metrics_{split}.csv"
    per_claim_file = output_dir / f"per_claim_{split}.csv"

    with summary_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "num_claims", "depth", *METRIC_NAMES])
        for e in evaluations:
            writer.writerow(
                [
                    e.run_name,
                    len(e.per_claim),
                    e.depth,
                    *(round(e.summary[name], 4) for name in METRIC_NAMES),
                ]
            )

    with per_claim_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["claim_id", "run", *METRIC_NAMES])
        for e in evaluations:
            for claim_id in sorted(e.per_claim, key=int):
                writer.writerow(
                    [
                        claim_id,
                        e.run_name,
                        *(round(e.per_claim[claim_id][name], 4) for name in METRIC_NAMES),
                    ]
                )

    return summary_file, per_claim_file
