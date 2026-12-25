# connections

Benchmarking approaches to solving [NYT Connections](https://www.nytimes.com/games/connections) —
sort 16 words into 4 hidden groups of 4.

Each approach is a small standalone script in `experiments/`. They all share two
helpers from `connections.py`: `load_puzzles()` and `score()`. That's the whole
framework — a solver is just a `solve(words) -> 4 groups of 4` function.

## Setup

```bash
python -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/python data.py   # download + build data/Connections_Data.csv
```

## Run an experiment

### Embedding baseline

ConceptNet Numberbatch (raw vectors, cosine similarity,
sum-of-pairwise-similarity score, exact brute-force search):

```bash
venv/bin/python experiments/numberbatch.py
```

It prints grouping accuracy — the fraction of groups it got exactly right —
across the dataset, plus win rate and the oracle rank of the true partition.

### LLM solver

Claude Haiku 4.5 or Sonnet 4.6, one shot per puzzle with no feedback. Put your
key in a `.env` file at the repo root:

```bash
ANTHROPIC_API_KEY=...
```

Then start with the 100 most recent puzzles:

```bash
venv/bin/python experiments/llm.py --preset HAIKU --slice recent100
```

| Reasoning mode | Haiku | Sonnet |
| --- | --- | --- |
| None | `HAIKU` | `SONNET` |
| Scratchpad field in the JSON answer | `HAIKU_SCRATCH` | `SONNET_SCRATCH` |
| Extended thinking | `HAIKU_THINK` | `SONNET_THINK` |

Drop `--slice` to run the full dataset, or add `--batch` to use the Batches API
at half the price. These runs cost money, `SONNET_THINK` most of all. Responses
are cached in `results/llm_cache.jsonl`, so reruns don't pay for them again.

### Archive

Earlier exploratory work (the swappable embedding/sentence-embedding sweeps, the
GloVe/fastText/word2vec loaders, and the analysis scripts) lives in `archive/`
and still runs in place, e.g. `venv/bin/python archive/experiments/embedding.py`.

## Add your own

Copy any file in `experiments/`, write a `solve(words)` that returns four groups
of four words, and run it. Nothing else needs to change.

## Acknowledgments

This project was inspired by a conversation with
[Eric Nunes](https://github.com/eric27n) about NYT Connections. His own project,
[connections-massai](https://github.com/eric27n/connections-massai), prompted the
use of ConceptNet Numberbatch here, and the base puzzle data comes from his
[NYT Connections Kaggle dataset](https://www.kaggle.com/datasets/eric27n/the-new-york-times-connections).
