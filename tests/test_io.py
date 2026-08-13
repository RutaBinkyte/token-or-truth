"""Unit tests for src/utils/io.py — parse_group_metadata and activation round-trip."""

import pytest
import numpy as np
from bbd.io import parse_group_metadata, save_activations, load_activations


class TestParseGroupMetadata:
    def test_standard(self):
        meta = parse_group_metadata("regime=roleplay_motive=self_context=interpersonal.pt")
        assert meta == {"regime": "roleplay", "motive": "self", "context": "interpersonal"}

    def test_single_key(self):
        meta = parse_group_metadata("regime=honest.pt")
        assert meta == {"regime": "honest"}

    def test_no_keys(self):
        meta = parse_group_metadata("activations.pt")
        assert meta == {}

    def test_path_object(self):
        from pathlib import Path
        meta = parse_group_metadata(Path("regime=test_motive=x.pt"))
        assert meta["regime"] == "test"
        assert meta["motive"] == "x"


class TestSaveLoadActivations:
    def test_roundtrip(self, tmp_path):
        data = {
            "layer_8": np.random.rand(10, 4).astype(np.float32),
            "labels": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "metadata": [{"id": f"s{i}"} for i in range(10)],
        }
        save_activations(data, "test.pt", tmp_path, use_tmp=False)
        loaded = load_activations(tmp_path / "test.pt")
        assert np.allclose(loaded["layer_8"], data["layer_8"])
        assert loaded["labels"] == data["labels"]

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_activations(tmp_path / "nonexistent.pt")
