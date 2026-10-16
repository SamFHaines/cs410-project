from pathlib import Path
from types import MappingProxyType
from typing import Any


def _parse_args() -> dict[str, Any]:
    from argparse import ArgumentParser
    parser = ArgumentParser()
    action_parser = parser.add_subparsers(dest="action", required=True)

    prepare_action_parser = action_parser.add_parser("prepare")
    prepare_action_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))
    prepare_action_parser.add_argument(
        "--output-dir", type=Path, default=Path("data/prepared/scifact")
    )

    args = parser.parse_args()
    return vars(args)


def _main_prepare(raw_dir: Path, output_dir: Path, **kwargs) -> None:
    from .dataset import SciFactDataset

    dataset = SciFactDataset(raw_dir)
    dataset.prepare(output_dir)

    print(f"Successfully processed {len(dataset.abstracts)} documents!")
    print()

    print(
        f"{'Split':<5}   {'Queries':<7}   {'Positive Pairs':<14}   "
        f"{'Eligible':<8}   {'Excluded':<8}"
    )
    for split in sorted(dataset.claims.keys()):
        print(f"{split:<5}", end="   ")
        print(f"{len(dataset.claims[split]):<7}", end="   ")
        if split == "test":
            print(f"{'--':<14}   {'--':<8}   {'--':<8}")
            continue
        print(f"{sum(len(x) for x in dataset.qrels(split).values()):<14}", end="   ")
        print(f"{len(dataset.evaluation_query_ids(split)):<8}", end="   ")
        print(f"{len(dataset.claims[split]) - len(dataset.evaluation_query_ids(split)):<8}")

    print()
    print(f"Output stored at: {str(output_dir)}")


ACTION_FUNCTIONS = MappingProxyType({
    "prepare": _main_prepare
})

if __name__ == "__main__":
    args = _parse_args()
    ACTION_FUNCTIONS[args['action']](**args)
