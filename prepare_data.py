#!/usr/bin/env python
"""Step 1: FITS -> patches -> over-blur -> LSR.

Products in <work-dir>/<BAND>/:
  blur.npy          GT patch convolved once with the PSF                  (target)
  blur_ringing.npy  LSR deconvolution of the over-blurred patch (GT*PSF*PSF):
                    the blur image plus the ringing that LSR introduces   (input)
  lsr_gt.npy        LSR deconvolution of GT*PSF, i.e. what the real pipeline sees;
                    only used by simulate_ringing.py to set the brightness scale
  observed.fits     full-frame observed coadd (GT convolved with the full PSF),
                    used as the 'observed' image by the gnuastro evaluation

Usage:
  python prepare_data.py --band VIS1 --data-dir data --work-dir outputs
"""

import argparse

import numpy as np
import torch
from astropy.convolution import convolve_fft
from astropy.io import fits
from scipy.signal import fftconvolve
from tqdm import tqdm

from common import add_common_args, band_dir, gt_path, load_gt_patches, load_psf, lsr, lsr_physics, psf_path


def write_observed(args, out):
    """GT (NaN -> 0) convolved with the full, re-centred PSF."""
    with fits.open(gt_path(args)) as hdul:
        hdu = next(h for h in hdul if h.data is not None and h.data.ndim == 2)
        gt, header = hdu.data.astype('f8'), hdu.header
    psf = fits.getdata(psf_path(args)).astype('f8')
    peak = np.unravel_index(psf.argmax(), psf.shape)
    centre = (psf.shape[0] // 2, psf.shape[1] // 2)
    psf = np.roll(psf, (centre[0] - peak[0], centre[1] - peak[1]), axis=(0, 1))
    psf /= psf.sum()
    obs = fftconvolve(np.nan_to_num(gt, nan=0.0), psf, mode='same').astype('<f4')
    fits.writeto(out, obs, header=header, overwrite=True)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--max-iter', type=int, default=100, help='iterations of the LSR solver')
    p.add_argument('--no-observed', action='store_true', help='skip writing observed.fits')
    args = p.parse_args()
    out = band_dir(args)

    gt = load_gt_patches(gt_path(args))
    psf = load_psf(psf_path(args))
    physics = lsr_physics(psf, args.device)
    n = len(gt)
    print(f'{args.band}: {n} patches')

    blur = np.zeros((n, *gt.shape[1:]), np.float32)
    blur_ringing = np.zeros_like(blur)
    lsr_gt = np.zeros_like(blur)

    conv = lambda imgs: np.stack([convolve_fft(im, psf, allow_huge=True) for im in imgs])
    to_t = lambda a: torch.from_numpy(a).float().unsqueeze(1).to(args.device)

    for s in tqdm(range(0, n, args.batch_size)):
        e = min(s + args.batch_size, n)
        b = conv(gt[s:e])            # GT * PSF
        ob = conv(b)                 # GT * PSF * PSF  (over-blur)
        blur[s:e] = b
        blur_ringing[s:e] = lsr(physics, to_t(ob), args.max_iter)[:, 0].cpu().numpy()
        lsr_gt[s:e] = lsr(physics, to_t(b), args.max_iter)[:, 0].cpu().numpy()

    np.save(out / 'blur.npy', blur)
    np.save(out / 'blur_ringing.npy', blur_ringing)
    np.save(out / 'lsr_gt.npy', lsr_gt)
    print(f'saved blur / blur_ringing / lsr_gt {blur.shape} to {out}')

    if not args.no_observed:
        write_observed(args, out / 'observed.fits')
        print(f'saved {out / "observed.fits"}')


if __name__ == '__main__':
    main()
