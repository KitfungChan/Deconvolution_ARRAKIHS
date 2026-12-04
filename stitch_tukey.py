#!/usr/bin/env python
"""Step 4b: stitch the deblurred patches back into a full image with Tukey weights.

Patches (128x128, step 64) are blended with a separable 2D Tukey window:
alpha=0 is a flat window (plain average), alpha=1 is a Hann window. Pixels not
covered by any patch (right/bottom border) and pixels that are NaN in the GT are
set to NaN. The output keeps the HDU layout and header of the GT file.

Output: <work-dir>/<BAND>/deblur_tukey.fits

Usage:
  python stitch_tukey.py --band VIS1 [--alpha 0.5]
"""

import argparse

import numpy as np
from astropy.io import fits

from common import PATCH, STEP, add_common_args, band_dir, gt_path


def tukey_1d(n, alpha):
    """Symmetric Tukey window sampled at pixel centres, so the end weights are > 0."""
    x = (np.arange(n) + 0.5) / n
    w = np.ones(n)
    if alpha <= 0:
        return w
    h = alpha / 2
    left, right = x < h, x > 1 - h
    w[left] = 0.5 * (1 + np.cos(2 * np.pi / alpha * (x[left] - h)))
    w[right] = 0.5 * (1 + np.cos(2 * np.pi / alpha * (x[right] - 1 + h)))
    return w


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument('--alpha', type=float, default=0.5, help='Tukey taper fraction, 0..1')
    p.add_argument('--patches', default=None, help='default: <work-dir>/<BAND>/deblur_patches.npy')
    args = p.parse_args()
    d = band_dir(args)

    patches = np.load(args.patches or d / 'deblur_patches.npy')
    w1 = tukey_1d(PATCH, args.alpha)
    window = np.outer(w1, w1)

    with fits.open(gt_path(args)) as hdul:
        idx = next(i for i, h in enumerate(hdul) if h.data is not None and h.data.ndim == 2)
        gt = hdul[idx].data
        H, W = gt.shape
        ny, nx = (H - PATCH) // STEP + 1, (W - PATCH) // STEP + 1
        assert patches.shape == (ny * nx, PATCH, PATCH), f'{patches.shape} patches do not match GT shape {gt.shape}'

        acc = np.zeros((H, W))
        wsum = np.zeros((H, W))
        patches = patches.reshape(ny, nx, PATCH, PATCH)
        for i in range(ny):
            for j in range(nx):
                y, x = i * STEP, j * STEP
                acc[y:y + PATCH, x:x + PATCH] += patches[i, j] * window
                wsum[y:y + PATCH, x:x + PATCH] += window

        img = np.full((H, W), np.nan, np.float32)
        covered = wsum > 0
        img[covered] = acc[covered] / wsum[covered]
        img[np.isnan(gt)] = np.nan

        hdul[idx].data = img
        hdul[idx].header['HISTORY'] = 'Deblurred: PSF conv -> LSR deconv -> diffusion deringing'
        hdul[idx].header['HISTORY'] = f'Stitched from {PATCH}x{PATCH} patches, step {STEP}, Tukey alpha={args.alpha}'
        out = d / 'deblur_tukey.fits'
        hdul.writeto(out, overwrite=True)

    print(f'{args.band}: {gt.shape}, {covered.mean():.2%} of pixels covered -> {out}')


if __name__ == '__main__':
    main()
