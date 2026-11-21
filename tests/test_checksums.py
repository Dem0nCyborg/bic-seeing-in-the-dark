"""Regenerate every low-light array and compare with the committed SHA-256 checksums.

Needs the dataset downloads (marked ``data``). Passing this on two machines is a
Phase 1 Exit Gate item: it proves every machine sees exactly the same noisy images.
"""
import json
from pathlib import Path

import pytest

from src.lowlight import compute_checksums
from src.utils import DATASETS

CHECKSUM_FILE = Path(__file__).with_name("lowlight_checksums.json")


def test_checksum_file_complete():
    ref = json.loads(CHECKSUM_FILE.read_text())["checksums"]
    # 3 datasets x 2 splits x (15 levels + labels)
    assert len(ref) == 3 * 2 * 16


@pytest.mark.data
@pytest.mark.parametrize("dataset", DATASETS)
def test_lowlight_checksums_regenerate(dataset):
    ref = json.loads(CHECKSUM_FILE.read_text())["checksums"]
    got = compute_checksums([dataset])
    bad = sorted(k for k, v in got.items() if ref.get(k) != v)
    assert not bad, f"{len(bad)} arrays differ from committed checksums: {bad[:5]}"
