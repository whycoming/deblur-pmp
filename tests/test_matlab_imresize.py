import numpy as np
from pmp_deblur.utils.matlab_imresize import imresize


def test_upsample_2x_shape():
    img = np.random.RandomState(0).rand(13, 17)
    out = imresize(img, scalar_scale=2.0)
    assert out.shape == (26, 34)


def test_downsample_half_shape():
    img = np.random.RandomState(0).rand(20, 30)
    out = imresize(img, scalar_scale=0.5)
    assert out.shape == (10, 15)


def test_explicit_output_shape():
    img = np.random.RandomState(0).rand(13, 17)
    out = imresize(img, output_shape=(7, 9))
    assert out.shape == (7, 9)


def test_value_range_preserved_on_uniform_input():
    img = np.full((20, 20), 0.5)
    out = imresize(img, scalar_scale=0.5)
    np.testing.assert_allclose(out, 0.5, atol=1e-10)
