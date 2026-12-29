import numpy as np
import pytest

from dehaze_core import compute_blind_spot_sectors, dehaze, normalize_heatmap, rescale


def test_rescale_clamps_and_resizes():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    out = rescale(img, 0.5)
    assert out.shape == (50, 100, 3)
    tiny = rescale(img, 0.001)
    assert tiny.shape == (1, 1, 3)


def test_dehaze_handles_hazy_and_black_frames():
    hazy = np.full((64, 64, 3), 180, dtype=np.uint8)
    hazy[20:40, 20:40] = (90, 120, 150)
    out = dehaze(hazy)
    assert out.shape == hazy.shape
    assert out.dtype == np.uint8

    black = np.zeros((16, 16, 3), dtype=np.uint8)
    out_b = dehaze(black)
    assert out_b.shape == black.shape
    assert not np.isnan(out_b).any()


def test_dehaze_rejects_invalid_input():
    with pytest.raises(ValueError):
        dehaze(np.zeros((10, 10), dtype=np.uint8))


def test_normalize_heatmap_uniform_and_varied():
    flat = np.full((20, 20), 5.0, dtype=np.float32)
    out_flat = normalize_heatmap(flat)
    assert out_flat.dtype == np.uint8 and out_flat.max() == 0

    acc = np.zeros((20, 20), dtype=np.float32)
    acc[5:15, 5:15] = 10.0
    out = normalize_heatmap(acc)
    assert out.dtype == np.uint8 and out.max() > 0


def test_blind_spot_sectors():
    assert compute_blind_spot_sectors(300) == (100, 200)
    assert compute_blind_spot_sectors(1) == (1, 2)
