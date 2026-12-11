#!/usr/bin/env python3
# ruff: noqa: E501
"""Figures for the README. Run: python3 figures.py  (writes into the folder above)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figkit import Fig  # noqa: E402

OUT = Path(__file__).resolve().parent.parent


def pipeline() -> Fig:
    f = Fig(
        760, 300,
        "Two measurements feed one fit. For a topic, CorpusFrequencyEstimator looks up how often "
        "it appears in a small corpus. A reference written by the language model being tested is "
        "scored by ReferenceOracle against CrossRef and Semantic Scholar. Records of model "
        "size, topic frequency and score are fitted by SigmoidScalingLaw, which then predicts "
        "recall for sizes and frequencies not measured.",
    )
    f.tag(24, 22, "One topic, one model: two measurements, one fit")
    f.box(24, 54, 130, 64, "topic", "quantum computing", id="topic")
    f.box(184, 54, 230, 64, "CorpusFrequencyEstimator", "how common is it in the corpus", id="freq")
    f.box(24, 150, 130, 64, "the LLM", "writes a reference", kind="ghost", id="llm")
    f.box(184, 150, 230, 64, "ReferenceOracle", "does the reference exist? 0 to 1", id="oracle")
    f.box(474, 102, 250, 64, "SigmoidScalingLaw", "fit(), predict(), predict_with_ci()", kind="accent", id="fit")
    f.link("topic", "freq")
    f.link("llm", "oracle")
    f.link("freq", "fit", a_side="r", b_side="l", b_at=0.25)
    f.link("oracle", "fit", a_side="r", b_side="l", b_at=0.75)
    f.text(24, 246, "The LLM under test is not part of this package: you supply its references.", "note")
    f.text(474, 190, "one record per model and topic:", "note")
    f.text(474, 206, "param_count, doc_freq_raw, recall_score", "ref")
    f.text(24, 284, "The fit predicts recall for model sizes and topic frequencies you did not measure.", "say")
    return f


if __name__ == "__main__":
    pipeline().save(OUT / "pipeline")
