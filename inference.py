#!/usr/bin/env python
"""Step 4a: deconvolve every patch of a band: PSF convolution -> LSR -> diffusion deringing.

Each GT patch is convolved with the PSF (the observed patch), deconvolved with LSR,
and the ringing is removed by sampling the conditional DDPM (1000 steps).
Output: <work-dir>/<BAND>/deblur_patches.npy, shape (n_patches, 128, 128).
Stitch it back into a full image with stitch_tukey.py.

Usage:
  python inference.py --band VIS1 [--model outputs/VIS1/model.pth] [--batch-size 32]
"""

import argparse
import warnings

import numpy as np
import torch
from astropy.convolution import convolve_fft
from diffusers import DDPMScheduler
from tqdm import tqdm

from common import AstroNorm, add_common_args, band_dir, gt_path, load_gt_patches, load_model, load_psf, lsr, lsr_physics, psf_path

warnings.filterwarnings('ignore', category=UserWarning)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument('--model', default=None, help='checkpoint (default: <work-dir>/<BAND>/model.pth)')
    p.add_argument('--batch-size', type=int, default=32, help='patches per batch; lower it if GPU memory is short')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    d = band_dir(args)
    torch.manual_seed(args.seed)

    gt = load_gt_patches(gt_path(args))
    psf = load_psf(psf_path(args))
    physics = lsr_physics(psf, args.device)
    model = load_model(args.model or d / 'model.pth', args.device).eval()
    scheduler = DDPMScheduler(num_train_timesteps=1000)
    norm = AstroNorm(stretch=100.0)

    n = len(gt)
    out = np.zeros((n, *gt.shape[1:]), np.float32)
    for s in tqdm(range(0, n, args.batch_size)):
        e = min(s + args.batch_size, n)
        obs = np.stack([convolve_fft(im, psf, allow_huge=True) for im in gt[s:e]])
        x_lsr = lsr(physics, torch.from_numpy(obs).float().unsqueeze(1).to(args.device))

        cond = norm.normalize(x_lsr)
        x = torch.randn_like(cond)
        with torch.no_grad():
            for t in scheduler.timesteps:
                eps = model(torch.cat([x, cond], dim=1), t).sample
                x = scheduler.step(eps, t, x).prev_sample
        x = norm.denormalize(x)
        x = x - x.amin(dim=(1, 2, 3), keepdim=True).clamp(max=0)  # shift each patch to be non-negative
        out[s:e] = x[:, 0].cpu().numpy()

    assert np.isfinite(out).all(), 'non-finite values in the output'
    np.save(d / 'deblur_patches.npy', out)
    print(f'saved {out.shape} to {d / "deblur_patches.npy"}')


if __name__ == '__main__':
    main()
