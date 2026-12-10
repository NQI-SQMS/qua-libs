"""Tests for the shared accumulated-demodulation helpers.

``chunk_grid_for`` is what keeps "Incompatible integration weight duration" compile errors
out of a run: the readout pulse length is derived from the chunk grid instead of being
written onto the pulse as requested, so the chunks always tile the integration weights.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.common_utils.accumulated_demod import chunk_grid_for  # noqa: E402


def test_exact_multiple_is_left_alone():
    grid = chunk_grid_for(8000, 16)
    assert grid == (8000, 500, 4)


def test_length_is_rounded_down_to_a_whole_chunk():
    """7000 ns over 160 ns chunks is 43.75 chunks; the QOP expects 43 x 160 = 6880 ns."""
    grid = chunk_grid_for(7000, 160)
    assert grid.length_ns == 6880
    assert grid.n_chunks == 43
    assert grid.samples_per_chunk == 40
    assert grid.n_chunks * 4 * grid.samples_per_chunk == grid.length_ns


@pytest.mark.parametrize("chunk_ns", [0, -16, 18, 2])
def test_chunk_off_the_4ns_grid_is_rejected(chunk_ns):
    """A chunk size that is not a whole number of 4 ns units would be silently floored."""
    with pytest.raises(ValueError, match="multiple of 4 ns"):
        chunk_grid_for(8000, chunk_ns)


def test_length_shorter_than_one_chunk_is_rejected():
    with pytest.raises(ValueError, match="shorter than one chunk"):
        chunk_grid_for(100, 160)
