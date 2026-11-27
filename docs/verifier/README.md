# Verifier example for the retrieval UI

This demo calls `verify_claim` on SciFact claim 1333 with the project’s BM25 and BGE-base retrievers, fused with convex combination. `verifier-example.json` contains a saved three-result response. It includes a SUPPORT assessment with its original sentence citation and two NEI assessments.

For a fresh checkout, run these commands from the repository root with Java available and the verifier implementation from [PR #34](https://github.com/SamFHaines/cs410-project/pull/34). Set `OPENAI_API_KEY` in your environment or the repository’s `.env` file before running the example.

```sh
python -m pip install -e '.[bm25]' openai pydantic python-dotenv
python -m scifact_search.cli prepare
python -m scifact_search.cli index-bm25
python docs/verifier/verifier_example.py
```

The script prints the response as JSON and can create the dense index on its first run. Use `--bm25-index` and `--dense-index-root` to point it to existing indexes elsewhere.

- Render `results` in their returned order. Each row contains `rank`, `score`, and an `abstract` with `doc_id`, `title`, and the original numbered `sentences`.
- Display `assessment.stance` as SUPPORT, CONTRADICT, or NEI. `assessment.explanation` is the verdict text. Each entry in `assessment.evidence` contains the matching zero-based `index` from the original abstract and its exact `text`. NEI carries an empty evidence list.
- When a paper’s assessment fails, the ranked row carries `assessment: null` and an `error` string. Keep the abstract visible and show that its assessment is unavailable. API-wide failures can stop the request.
