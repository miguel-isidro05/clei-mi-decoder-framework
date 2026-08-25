from __future__ import annotations

import json

import pytest

from scripts.run_benchmark import validate_resume_seed


def test_resume_rejects_existing_cells_with_a_different_seed(tmp_path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "within_split__slideON__CSPLDA__S02.json").write_text(
        json.dumps({"seed": 0})
    )

    with pytest.raises(ValueError, match="different seed"):
        validate_resume_seed(raw_dir, seed=1)
