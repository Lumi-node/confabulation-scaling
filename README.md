# Confabulation Scaling

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10 or later">
  <a href="https://automate-capture.github.io/confabulation-scaling/"><img src="https://img.shields.io/badge/docs-site-blue.svg" alt="Documentation"></a>
</p>

Confabulation Scaling is a set of Python tools for fitting a curve that relates how well a language model recalls real references to the model's size and to how common the topic is.

**Status:** an experimental implementation, installed from source. The pieces are tested only on synthetic data and mocked responses (21 test functions in `tests/`). The repository contains no measurements of any real language model and no trained or fitted result.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/pipeline-dark.svg">
    <img src="docs/assets/figures/pipeline-light.svg" alt="Two measurements feed one fit. For a topic, CorpusFrequencyEstimator looks up how often it appears in a small corpus. A reference written by the language model being tested is scored by ReferenceOracle against CrossRef and Semantic Scholar. Records of model size, topic frequency and score are fitted by SigmoidScalingLaw, which then predicts recall for sizes and frequencies not measured." width="792">
  </picture>
</p>

Language models sometimes cite papers that do not exist. The idea is that this should depend on two things you can measure: how many parameters the model has, and how often the topic appears in text. The code supplies three parts: a frequency estimate for a topic from a small corpus index (`CorpusFrequencyEstimator`, built with `CorpusDownloader` and `IndexBuilder`), a check of whether a reference exists (`ReferenceOracle`), and a fit of `recall = sigmoid(alpha * log10(params) + beta * log10(frequency + 1) + gamma)` (`SigmoidScalingLaw`). What the package does not contain is the step that asks a model for references: you provide the model's output and its size.

## Install

```bash
git clone https://github.com/Automate-Capture/confabulation-scaling.git
cd confabulation-scaling
pip install .
pip install scipy python-Levenshtein
```

The repository is `confabulation-scaling`; the Python package is `confabulation_scaling`. Python 3.10 or later. `pyproject.toml` declares only NumPy and requests, but `sigmoid_fitter.py` imports SciPy and `oracle.py` imports `Levenshtein` (from `python-Levenshtein`), so the second line is needed for those two modules.

## Try it

Fit the curve. The records below are **synthetic**: they were generated from a known formula (alpha 2.0, beta 1.5, gamma -22), so the fit recovers those numbers and says nothing about real models. Each record needs `param_count`, `doc_freq_raw` (documents per million) and `recall_score` (0 to 1), and at least three records are needed because there are three coefficients.

```python
import math

from confabulation_scaling.sigmoid_fitter import SigmoidScalingLaw

records = []
for params in [1e9, 7e9, 70e9, 175e9]:
    for freq in [1, 10, 100, 1000]:
        z = 2.0 * math.log10(params) + 1.5 * math.log10(freq + 1) - 22.0
        records.append({"param_count": params, "doc_freq_raw": freq, "recall_score": 1 / (1 + math.exp(-z))})

law = SigmoidScalingLaw()
print(law.fit(records))                                   # {'alpha': 2.0..., 'beta': 1.5..., 'gamma': -22.0...}
print(law.predict(param_count=30e9, doc_freq_raw=75.0))   # about 0.86
print(law.predict_with_ci(param_count=1e12, doc_freq_raw=75.0))  # {'prediction': ..., 'ci_lower': ..., 'ci_upper': ...}
```

Estimate how common a topic is. There is no index in the repository (`src/confabulation_scaling/data/` is empty), so build one first. Downloading calls the Semantic Scholar and Wikipedia web APIs and is slow for large `n`:

```python
from pathlib import Path

from confabulation_scaling.corpus import CorpusFrequencyEstimator
from confabulation_scaling.data_downloader import CorpusDownloader
from confabulation_scaling.index_builder import IndexBuilder

downloader = CorpusDownloader()                      # caches under ~/.cache/confabulation_scaling/
abstracts = downloader.fetch_arxiv_abstracts(n=500)  # paper abstracts found through Semantic Scholar search
wiki = downloader.fetch_wikipedia_sample(n=200)      # introductions of random Wikipedia articles

builder = IndexBuilder()
index = builder.build(abstracts_path=abstracts, wiki_path=wiki)
builder.save(index, Path("corpus_index.json.gz"))

estimator = CorpusFrequencyEstimator(index_path=Path("corpus_index.json.gz"))
print(estimator.estimate("quantum computing"))       # log10(documents per million + 1)
```

`estimate()` returns the value already on a log scale, while `SigmoidScalingLaw` takes the raw per-million value and applies the log itself. To pass an estimate on, use `10 ** estimate - 1`.

Check one reference. This queries CrossRef and Semantic Scholar over the network:

```python
from confabulation_scaling.oracle import ReferenceOracle

oracle = ReferenceOracle()
score = oracle.verify({"title": "Scaling Laws for Neural Language Models", "year": 2020, "authors": ["Jared Kaplan"]})
print(score)  # 0 to 1: 0.6 title similarity + 0.3 year match + 0.1 first-author surname similarity, best candidate
```

## What is and is not measured

Nothing here is measured on a real model. The repository holds no collected references, no recall scores, no corpus index and no results file. The tests (`pytest tests/`, after `pip install pytest`) use synthetic records and mocked network calls.

The project's paper (`paper/Confabulation-Scaling-Young2026.pdf`, source `paper/main.tex`) reports hallucination rates for 7B, 13B and 70B models on 50 topics and an R-squared of 0.89. No data, prompts, model-calling code or results file in the repository supports those numbers, and the paper describes the code differently from how it is written here (an oracle that wraps an LLM API and a maximum-likelihood fit, against a reference checker and a least-squares fit). They are not reproduced here.

## Reference

| Class (module) | Method | What it does |
|---|---|---|
| `CorpusDownloader` (`data_downloader`) | `fetch_arxiv_abstracts(n=50000) -> Path` | Saves up to `n` abstracts, found by ten machine-learning search queries on Semantic Scholar |
| | `fetch_wikipedia_sample(n=10000) -> Path` | Saves up to `n` random Wikipedia article introductions |
| `IndexBuilder` (`index_builder`) | `build(abstracts_path, wiki_path) -> dict` | Documents per million for every one-word and two-word phrase |
| | `save(index, path)`, `load(path) -> dict` | Gzipped JSON |
| `CorpusFrequencyEstimator` (`corpus`) | `estimate(topic) -> float` | `log10(f + 1)` where `f` is the highest per-million value among the topic's words and word pairs; default index path `src/confabulation_scaling/data/index.json.gz` |
| `ReferenceOracle` (`oracle`) | `verify(reference: dict) -> float` | Best match score over up to five CrossRef and five Semantic Scholar candidates; 0.0 for an empty title or no candidates |
| `SigmoidScalingLaw` (`sigmoid_fitter`) | `fit(records) -> dict` | Least-squares fit with SciPy `curve_fit`; `alpha` and `beta` are constrained to be non-negative |
| | `predict(param_count, doc_freq_raw) -> float` | Predicted recall |
| | `predict_with_ci(param_count, doc_freq_raw, z_score=1.96) -> dict` | Prediction with `ci_lower` and `ci_upper` from the fit covariance |

## Background

The repository does not name a single paper that it implements. Its own write-up is the paper above, and the [research page](https://automate-capture.github.io/confabulation-scaling/research/) cites scaling-law work (Kaplan et al., 2020; Hoffmann et al., 2022) as context.

This is one of the organisation's experimental implementations. Published code alone does not establish independent reproduction or production readiness.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
