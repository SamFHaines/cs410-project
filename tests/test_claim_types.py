import csv
import json

import pytest

from scifact_search import cli
from scifact_search.claim_types import (
    NEGATION_PATTERN,
    NUMBER_PATTERN,
    SYMBOL_PATTERN,
    content_words,
    has_rare_term,
    label_claims,
    word_overlap,
    write_claim_types,
)
from scifact_search.dataset import SciFactDataset


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Statins do not reduce mortality.", True),
        ("Macrolides have no protective effect.", True),
        ("No association was found.", True),
        ("Aspirin doesn't prevent cancer.", True),
        ("Exercise improves vasodilation mediated by NO.", False),
        ("Notch signalling drives nodal growth.", False),
        ("Aspirin reduces fever.", False),
    ],
)
def test_negation_pattern(text, expected):
    assert (NEGATION_PATTERN.search(text) is not None) is expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Incidence decreased by 10% since 1979.", True),
        ("Taking 400mg of vitamin E helps.", True),
        ("1/2000 in UK have abnormal PrP positivity.", True),
        ("Participating in six months of activity helps.", True),
        ("The risk is ten times higher.", True),
        ("A 2-fold increase was seen.", True),
        ("APOE4 expression increases tau.", False),
        ("Responsiveness to interleukin-2 is reduced.", False),
        ("Pretreatment with the Arp2/3 inhibitor helps.", False),
        ("Phosphatidylinositide 3-kinase and 3,4-biphosphate levels rise.", False),
        ("Resistance to Type 1 Diabetes increases.", False),
        ("Stabilizing +1 nucleosomes slows activation.", False),
        ("Carriers of BRCA 1 variants are at risk.", True),
        ("Mortality fell (10%) over the decade.", False),
        ("Aspirin reduces fever.", False),
    ],
)
def test_number_pattern(text, expected):
    assert (NUMBER_PATTERN.search(text) is not None) is expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("BRCA1 mutations raise risk.", True),
        ("ADAR1 binds to Dicer.", True),
        ("IL-6 and p53 interact.", True),
        ("TNF-α drives inflammation.", True),
        ("Levels of mRNA fall.", True),
        ("Incidence in the UK fell.", True),
        ("Aspirin reduces fever.", False),
        ("A 2-fold increase in 50mg doses.", False),
    ],
)
def test_symbol_pattern(text, expected):
    assert (SYMBOL_PATTERN.search(text) is not None) is expected


def test_has_rare_term():
    df = {"varenicline": 3, "smoking": 400, "tirasemtiv": 0, "abc": 1}
    assert has_rare_term("Varenicline helps smoking cessation.", df)
    assert not has_rare_term("Smoking is harmful.", df)
    assert not has_rare_term("Tirasemtiv works.", df)
    assert not has_rare_term("abc works.", df)
    assert has_rare_term("Varenicline helps.", df, max_df=3)
    assert not has_rare_term("Varenicline helps.", df, max_df=2)


def test_content_words_drop_stopwords_and_punctuation():
    assert content_words("The statins, in fact, ARE effective!") == {"statins", "fact", "effective"}


def test_content_words_drop_single_letters_but_keep_digits_and_greek():
    assert content_words("T cells in 2 groups") == {"cells", "2", "groups"}
    assert content_words("Deletion of αvβ8") == {"deletion", "αvβ8"}


def test_word_overlap_uses_best_abstract():
    claim = "Statins lower cholesterol"
    assert word_overlap(claim, ["Statins lower cholesterol levels."]) == 1.0
    assert word_overlap(claim, ["Aspirin and fever.", "Statins in practice."]) == 0.3333
    assert word_overlap(claim, []) == 0.0
    assert word_overlap("the of and", ["anything"]) == 0.0


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


@pytest.fixture
def dataset(tmp_path):
    _write_jsonl(
        tmp_path / "corpus.jsonl",
        [
            {
                "doc_id": 1,
                "title": "Statins",
                "abstract": ["Statins lower cholesterol."],
                "structured": False,
            },
            {
                "doc_id": 2,
                "title": "Aspirin",
                "abstract": ["Aspirin does not reduce fever in carriers."],
                "structured": False,
            },
            {
                "doc_id": 3,
                "title": "Vitamin D",
                "abstract": ["Vitamin D and bone density."],
                "structured": False,
            },
        ],
    )
    support = [{"sentences": [0], "label": "SUPPORT"}]
    contradict = [{"sentences": [0], "label": "CONTRADICT"}]
    _write_jsonl(
        tmp_path / "claims_dev.jsonl",
        [
            {
                "id": 10,
                "claim": "Statins lower cholesterol.",
                "cited_doc_ids": [1],
                "evidence": {"1": support},
            },
            {
                "id": 2,
                "claim": "Aspirin does not reduce fever in 50% of BRCA1 carriers.",
                "cited_doc_ids": [2],
                "evidence": {"2": contradict},
            },
            {
                "id": 7,
                "claim": "Vitamin D supplementation improves cognition in older adults.",
                "cited_doc_ids": [1, 3],
                "evidence": {"1": support, "3": support},
            },
            {"id": 8, "claim": "Unjudged claim.", "cited_doc_ids": [], "evidence": {}},
        ],
    )
    _write_jsonl(
        tmp_path / "claims_train.jsonl",
        [
            {"id": 1, "claim": "Statins work.", "cited_doc_ids": [1], "evidence": {"1": support}},
        ],
    )
    _write_jsonl(tmp_path / "claims_test.jsonl", [{"id": 20, "claim": "Anything."}])
    return SciFactDataset(tmp_path)


def test_label_claims(dataset):
    rows, cutoffs = label_claims(dataset, "dev")
    by_id = {r.claim_id: r for r in rows}

    assert [r.claim_id for r in rows] == ["2", "7", "10"]
    assert cutoffs.num_claims == 3

    assert by_id["10"].word_overlap == 1.0 and not by_id["10"].low_overlap
    assert by_id["2"].has_negation and by_id["2"].has_number and by_id["2"].has_specialized_name
    assert by_id["2"].label == "CONTRADICT" and by_id["10"].label == "SUPPORT"
    assert by_id["7"].num_relevant == 2
    assert by_id["2"].word_overlap == round(5 / 7, 4)
    assert by_id["7"].word_overlap == round(1 / 6, 4)
    assert cutoffs.overlap_median == round(5 / 7, 4)
    assert [r.claim_id for r in rows if r.low_overlap] == ["2", "7"]
    assert by_id["2"].has_specialized_name and by_id["2"].has_acronym_or_symbol

    assert cutoffs.length_median == 8
    assert {r.claim_id: r.length_bucket for r in rows} == {"2": "long", "7": "short", "10": "short"}


def test_label_claims_rejects_mixed_evidence_labels(dataset, monkeypatch):
    from scifact_search.models import Claim, Evidence

    original = dataset.claims["dev"]["10"]
    abstract = next(iter(original.evidence))
    mixed = Claim(
        original.claim_id,
        original.text,
        "dev",
        original.cited_abstracts,
        {
            abstract: (
                Evidence("SUPPORT", abstract.sentences),
                Evidence("CONTRADICT", abstract.sentences),
            ),
        },
    )
    claims = dict(dataset.claims)
    claims["dev"] = {**dataset.claims["dev"], "10": mixed}
    monkeypatch.setattr(dataset, "claims", claims)

    with pytest.raises(ValueError, match="expected one"):
        label_claims(dataset, "dev")


def test_label_claims_rejects_test_split(dataset):
    with pytest.raises(ValueError, match="train or dev"):
        label_claims(dataset, "test")


def test_write_claim_types(tmp_path, dataset):
    rows, cutoffs = label_claims(dataset, "dev")
    path = tmp_path / "out" / "claim_types_dev.csv"
    assert write_claim_types(rows, cutoffs, path) == 3

    with path.open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    assert list(records[0]) == [
        "claim_id",
        "word_overlap",
        "low_overlap",
        "has_negation",
        "has_number",
        "has_acronym_or_symbol",
        "has_rare_term",
        "has_specialized_name",
        "claim_length",
        "length_bucket",
        "label",
        "num_relevant",
    ]
    assert records[0]["claim_id"] == "2" and records[0]["has_negation"] == "True"

    sidecar = json.loads((tmp_path / "out" / "claim_types_dev.csv.json").read_text())
    assert sidecar == {
        "split": "dev",
        "num_claims": 3,
        "overlap_median": cutoffs.overlap_median,
        "length_median": 8.0,
        "rare_term_max_df": 5,
    }
    assert all(
        (float(r["word_overlap"]) <= sidecar["overlap_median"]) == (r["low_overlap"] == "True")
        for r in records
    )


def test_label_claims_cli(tmp_path, dataset, capsys):
    output = tmp_path / "out" / "labels.csv"
    assert (
        cli.main(
            ["label-claims", "--split", "dev", "--raw-dir", str(tmp_path), "--output", str(output)]
        )
        == 0
    )
    assert "Wrote 3 dev claims" in capsys.readouterr().out
    assert output.is_file()


def test_label_claims_cli_rejects_test_split():
    with pytest.raises(SystemExit):
        cli._parse_args(["label-claims", "--split", "test"])


def _claim_types(claim_id, **flags):
    from scifact_search.claim_types import ClaimTypes

    values = {
        c: False
        for c in (
            "low_overlap",
            "has_negation",
            "has_number",
            "has_acronym_or_symbol",
            "has_rare_term",
            "has_specialized_name",
        )
    }
    values.update(flags)
    return ClaimTypes(
        claim_id=claim_id,
        word_overlap=0.5,
        claim_length=10,
        length_bucket="short",
        label="SUPPORT",
        num_relevant=1,
        **values,
    )


def _population(size=60):
    columns = (
        "low_overlap",
        "has_negation",
        "has_number",
        "has_acronym_or_symbol",
        "has_rare_term",
        "has_specialized_name",
    )
    return [
        _claim_types(str(i), **{columns[i % 6]: True, columns[(i + 1) % 6]: i % 2 == 0})
        for i in range(size)
    ]


def test_stratified_sample_meets_minimums():
    from scifact_search.claim_types import CHECK_COLUMNS, stratified_sample

    sample = stratified_sample(_population(), n=40, min_each=5, seed=0)
    assert len(sample) == 40 and len({r.claim_id for r in sample}) == 40
    for column in CHECK_COLUMNS:
        positives = sum(getattr(r, column) for r in sample)
        assert positives >= 5 and len(sample) - positives >= 5
    assert [r.claim_id for r in sample] == sorted((r.claim_id for r in sample), key=int)
    assert sample == stratified_sample(_population(), n=40, min_each=5, seed=0)


def test_stratified_sample_errors():
    from scifact_search.claim_types import stratified_sample

    with pytest.raises(ValueError, match="Not enough claims"):
        stratified_sample([_claim_types(str(i)) for i in range(50)], n=40, min_each=5, seed=0)
    with pytest.raises(ValueError, match="more than n"):
        stratified_sample(_population(), n=8, min_each=5, seed=0)
    with pytest.raises(ValueError, match="fewer than n"):
        stratified_sample(_population(), n=100, min_each=1, seed=0)


def test_write_label_sample(tmp_path):
    from scifact_search.claim_types import write_label_sample

    rows = _population()
    claims = {r.claim_id: type("C", (), {"text": f"Claim {r.claim_id}."})() for r in rows}
    counts = write_label_sample(rows, claims, tmp_path / "s.csv", n=40, min_each=5, seed=1)

    with (tmp_path / "s.csv").open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    assert len(records) == 40
    assert records[0]["claim"].startswith("Claim ") and records[0]["has_number_correct"] == ""
    sidecar = json.loads((tmp_path / "s.csv.json").read_text())
    assert sidecar["seed"] == 1
    assert sidecar["counts"]["has_number"] == {
        "positive": counts["has_number"][0],
        "negative": counts["has_number"][1],
    }
