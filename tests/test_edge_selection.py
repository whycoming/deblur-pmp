import numpy as np
from pmp_deblur.utils.edge_selection import threshold_pxpy_v1


def test_returns_three_outputs_conv2_valid_shape():
    """Faithful MATLAB port: px, py have shape (H-1, W-1) matching conv2-valid."""
    img = np.random.RandomState(0).rand(64, 64)
    out = threshold_pxpy_v1(img, psf_size=15)
    assert len(out) == 3
    px, py, thr = out
    assert px.shape == (img.shape[0] - 1, img.shape[1] - 1)
    assert py.shape == (img.shape[0] - 1, img.shape[1] - 1)
    assert isinstance(thr, float) or np.isscalar(thr)


def test_thresholded_gradients_sparser_than_raw():
    """Most gradients should be masked out by the threshold step."""
    img = np.random.RandomState(0).rand(128, 128)
    px, py, _ = threshold_pxpy_v1(img, psf_size=15)
    raw_count = np.count_nonzero(np.diff(img, axis=1))
    selected_count = np.count_nonzero(px)
    assert selected_count < raw_count


def test_threshold_decays_when_provided():
    """When a threshold is provided, the returned value is decayed by 1.1 (MATLAB literal)."""
    img = np.random.RandomState(0).rand(64, 64)
    _, _, thr1 = threshold_pxpy_v1(img, psf_size=15)
    _, _, thr2 = threshold_pxpy_v1(img, psf_size=15, threshold=thr1)
    np.testing.assert_allclose(thr2, thr1 / 1.1, rtol=1e-12)


def test_direction_balanced_threshold():
    """Synthetic image with mostly horizontal edges should still produce
    non-empty thresholded gradients along all 4 angular quadrants
    (the histogram-by-quadrant threshold guarantees each direction has
    >= max(psf_size)*20 samples)."""
    rng = np.random.RandomState(0)
    img = rng.rand(128, 128) * 0.1  # weak texture
    # Add strong horizontal edges
    img[32, :] += 0.5
    img[64, :] += 0.5
    img[96, :] += 0.5
    px, py, _ = threshold_pxpy_v1(img, psf_size=15)
    # py is the vertical gradient — should have non-zero values from the strong horizontal edges
    assert np.count_nonzero(py) > 0
    # px is the horizontal gradient — even with weak texture, the direction-balanced
    # threshold should keep some horizontal gradients
    assert np.count_nonzero(px) > 0
