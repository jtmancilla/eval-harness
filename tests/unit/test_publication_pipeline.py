"""Configuration tests for the publication pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.eval.publication_pipeline import (
    _expand_patterns,
    load_publication_config,
)


def test_canonical_publication_configuration_is_complete() -> None:
    config = load_publication_config(Path("configs/publication.yaml"))

    assert config.model_name == "gpt-6-astra"
    assert config.seed == 42
    assert config.bootstrap_resamples == 10000
    assert len(config.datasets) == 2
    assert {dataset.name for dataset in config.datasets} == {"stratified", "live_5k"}
    assert all(dataset.scenario_key_fields for dataset in config.datasets)


def test_input_expansion_requires_matches_and_rejects_duplicates() -> None:
    with pytest.raises(FileNotFoundError, match="No inputs matched"):
        _expand_patterns(("results/definitely-not-a-real-input.jsonl",))

    with pytest.raises(ValueError, match="duplicate files"):
        _expand_patterns(("configs/publication.yaml", "configs/publication.yaml"))
