# Contributing

## Setup

Follow [Quick start on Windows](README.md#quick-start-on-windows) in the README
(macOS and Linux commands are there too). `.env.example` has settings for several
providers. To work without a model, see
[Try it without a model](README.md#try-it-without-a-model).

## Checks

Run all of these before proposing a change. None needs a model or an API key. From
the repository root in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest -c backend\pytest.ini backend
```

```powershell
npm.cmd --prefix frontend run typecheck
```

```powershell
npm.cmd --prefix frontend test
```

```powershell
npm.cmd --prefix frontend run build
```

On macOS or Linux, with the virtual environment activated: `python -m pytest` in
`backend/`, and the same `npm` scripts in `frontend/`.

The tests use deterministic fakes, or a stand-in model server on `127.0.0.1`, so
they make no outside network calls and need no downloaded model.

Dependency versions used for local testing are in `backend/constraints.txt` and
`frontend/package-lock.json`. The CI workflow installs the backend without the
constraints file, so it can resolve newer versions.

## Ground rules

- **Keep the comparison fair.** The two pipelines share the corpus, the embedder,
  the model client and the prompt in `app/prompting.py`. Tests check that the two
  prompts differ only in the retrieved context; change the prompt there, never in one
  pipeline.
- **A failure is not a zero.** A run without a result has `null` metrics and is left
  out of both sides' averages. Do not substitute a default score.
- **Never hardcode a metric.** Everything in `evaluation/metrics.py` is computed
  from the ground truth in `dataset/benchmark.py`.
- **Do not present test output as results.** Output from the fixture model server is
  labelled by the application; keep it that way.
- **Keep the example chain split across documents.**
  `test_chain_is_split_across_documents` checks the Phoenix chain in four named
  documents. It does not check the other documents, so read them when editing the
  corpus.
- **Extend the ontology, don't bypass it.** New relationships need an entry in
  `semantic_rag/ontology.py` with an explicit source/target signature; extraction
  rejects anything that does not match.
