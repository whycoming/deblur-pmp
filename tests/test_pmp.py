import numpy as np
from pmp_deblur.core.pmp import find_min_pixels


def test_6x6_patch_size_3_two_per_axis():
    """6x6 image, patch_size=3 -> 2x2=4 patches, one min per patch."""
    img = np.array([
        [0.9, 0.8, 0.7,  0.6, 0.5, 0.4],
        [0.1, 0.2, 0.3,  0.9, 0.8, 0.7],   # 0.1 is min of top-left 3x3
        [0.8, 0.7, 0.6,  0.5, 0.4, 0.3],
        # ----
        [0.7, 0.6, 0.5,  0.4, 0.3, 0.2],
        [0.05, 0.4, 0.3, 0.99, 0.8, 0.7],  # 0.05 is min of bottom-left 3x3
        [0.6, 0.5, 0.4,  0.3, 0.2, 0.0],   # 0.0 is min of bottom-right 3x3
    ])
    J, Mask = find_min_pixels(img, patch_size=3)
    # Exactly 4 patches → 4 selected pixels in Mask
    assert Mask.sum() == 4
    # Top-left patch min is 0.1 at (1, 0)
    assert Mask[1, 0] == 1 and J[1, 0] == 0.1
    # Bottom-left patch min is 0.05 at (4, 0)
    assert Mask[4, 0] == 1 and J[4, 0] == 0.05
    # Bottom-right patch min is 0.0 at (5, 5)
    assert Mask[5, 5] == 1 and J[5, 5] == 0.0
    # Top-right patch img[0:3, 3:6] = [[0.6,0.5,0.4],[0.9,0.8,0.7],[0.5,0.4,0.3]] -> min 0.3 at (2, 5)
    assert Mask[2, 5] == 1 and J[2, 5] == 0.3


def test_uniform_image_picks_one_per_patch():
    """Uniform image: each patch picks one arbitrary location (well-defined argmin tiebreak)."""
    img = np.full((10, 10), 0.5)
    J, Mask = find_min_pixels(img, patch_size=5)
    # patch_size=5, along 10 we get ceil(10/5) = 2 patches → 2x2 = 4 selected
    assert Mask.sum() == 4
    assert np.all(J[Mask > 0] == 0.5)
    assert np.all(J[Mask == 0] == 0)


def test_clamped_last_patch():
    """100-pixel axis with patch_size=31 → 4 patches (31,31,31,7). Last patch is smaller."""
    img = np.zeros((1, 100))
    img[0, 99] = -1.0  # min in the last (clamped) patch
    J, Mask = find_min_pixels(img, patch_size=31)
    assert Mask[0, 99] == 1
    assert J[0, 99] == -1.0
    # 4 patches along axis-1, 1 patch along axis-0 (size 1) → 4 selected
    assert Mask.sum() == 4


def test_not_sliding_window():
    """Sanity: with sliding-window, every pixel would be selected. Here far fewer."""
    rng = np.random.RandomState(0)
    img = rng.rand(100, 100)
    _, Mask = find_min_pixels(img, patch_size=31)
    # patch_size 31, image 100×100 → ceil(100/31)=4 along each axis = 16 patches total
    assert Mask.sum() == 16


def test_patch_size_matches_matlab_count():
    """255x255 image with patch_size=6 (MATLAB opts.r for Levin) → ceil(255/6)^2 = 43^2 patches."""
    rng = np.random.RandomState(0)
    img = rng.rand(255, 255)
    _, Mask = find_min_pixels(img, patch_size=6)
    expected = int(np.ceil(255 / 6)) ** 2
    assert Mask.sum() == expected, f"{Mask.sum()} != {expected}"
