from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def test_reset_refuses_to_remove_a_results_directory_containing_data() -> None:
    root = Path(__file__).resolve().parents[1]
    target = root / "results" / "pytest_dataset_guard"
    data_dir = target / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    marker = data_dir / "S02.mat"
    marker.write_text("test dataset marker")

    try:
        env = {
            **os.environ,
            "CLEI_RESULTS_DIR": str(target),
            "CLEI_DATA_DIR": str(data_dir),
        }
        result = subprocess.run(
            ["bash", "scripts/reset_results.sh", "--yes"],
            cwd=root,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 1
        assert marker.exists()
    finally:
        shutil.rmtree(target, ignore_errors=True)
