import numpy as np
import pytest
from pmp_deblur.utils.fft_helpers import psf2otf, otf2psf, opt_fft_size, wrap_boundary_liu


class TestPsf2otf:
    def test_zero_psf_returns_zero_otf(self):
        psf = np.zeros((3, 3))
        otf = psf2otf(psf, (8, 8))
        assert otf.shape == (8, 8)
        assert np.all(otf == 0)

    def test_3x3_box_in_16x16_roundtrip(self):
        """OTF should equal the FFT of corner-padded + circshifted PSF."""
        psf = np.ones((3, 3), dtype=np.float64) / 9.0
        shape = (16, 16)
        otf = psf2otf(psf, shape)
        psf_padded = np.zeros(shape, dtype=np.float64)
        psf_padded[:3, :3] = psf
        # Shift by -floor(3/2) = -1 along each axis (based on original PSF size)
        expected = np.fft.fft2(np.roll(psf_padded, (-1, -1), axis=(0, 1)))
        np.testing.assert_allclose(otf, expected, rtol=1e-12, atol=1e-12)

    def test_shift_uses_original_psf_size_not_padded(self):
        """Regression for the most common psf2otf bug."""
        # 5x5 PSF, padded to 32x32 — shift should be -2, NOT -16.
        psf = np.zeros((5, 5)); psf[2, 2] = 1.0  # delta at center
        otf = psf2otf(psf, (32, 32))
        # A centered delta becomes an all-ones OTF if shifted correctly:
        np.testing.assert_allclose(np.abs(otf), 1.0, rtol=1e-12, atol=1e-12)

    def test_rejects_psf_larger_than_shape(self):
        with pytest.raises(ValueError):
            psf2otf(np.ones((10, 10)), (8, 8))


class TestOtf2psf:
    def test_otf2psf_inverts_psf2otf(self):
        psf = np.array([[0.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 0.0]]) / 6.0
        otf = psf2otf(psf, (32, 32))
        recovered = otf2psf(otf, psf.shape)
        np.testing.assert_allclose(recovered, psf, rtol=1e-10, atol=1e-12)


class TestOptFftSize:
    def test_returns_size_at_least_input(self):
        for n in [7, 13, 100, 257, 1023]:
            assert opt_fft_size(n) >= n

    def test_returns_small_prime_factor_size(self):
        # opt_fft_size(100) should be one of: 100, 108, 112, 120, 125, 128 ...
        # All factor into {2, 3, 5, 7}.
        for n in [50, 100, 200, 500]:
            r = opt_fft_size(n)
            x = r
            for p in (2, 3, 5, 7):
                while x % p == 0:
                    x //= p
            assert x == 1, f"opt_fft_size({n}) = {r} has large prime factor"

    def test_accepts_pair(self):
        h, w = opt_fft_size((100, 257))
        assert h >= 100 and w >= 257


class TestWrapBoundaryLiu:
    def test_output_shape_matches_request(self):
        img = np.random.RandomState(0).rand(80, 100)
        out = wrap_boundary_liu(img, (128, 144))
        assert out.shape == (128, 144)

    def test_interior_unchanged(self):
        img = np.random.RandomState(1).rand(80, 100)
        out = wrap_boundary_liu(img, (128, 144))
        np.testing.assert_array_equal(out[:80, :100], img)

    def test_boundary_continuous(self):
        """Liu's method produces a periodic extension — column 0 and last column should differ
        by less than a non-extended image's column difference for a smooth-but-not-periodic input."""
        img = np.linspace(0, 1, 80*100).reshape(80, 100)  # smooth ramp, non-periodic
        out = wrap_boundary_liu(img, (96, 120))
        # The extension fills rows 80:96 and cols 100:120. Check periodicity at boundary:
        wrap_diff = np.abs(out[0, :] - out[-1, :]).mean()
        raw_diff = np.abs(img[0, :] - img[-1, :]).mean()
        assert wrap_diff < raw_diff * 0.3
