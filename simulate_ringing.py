#!/usr/bin/env python
"""Step 2: simulate LSR ringing on mock galaxy fields.

The over-blur pairs from prepare_data.py are used to measure the ringing that LSR
adds, which is then painted onto mock images of compact sources:

  1. Source ringing: around bright peaks of the blur images, cut (blur_ringing - blur)
     stamps, divide by the peak value, take the median and azimuthally average it.
     This gives a radial template for a source of unit peak flux.
  2. Edge ringing: the patch-border ringing of a real over-blur pair, tapered towards
     the interior and randomly rotated.
  3. Mock image: 30-49 elliptical Gaussian sources with a brightness range set by the
     LSR images of the real data (lsr_gt.npy). Input = galaxy + source ringing + edge
     ringing, target = galaxy.

Products in <work-dir>/<BAND>/: mock.npy (target), mock_ringing.npy (input).

Usage:
  python simulate_ringing.py --band VIS1 [--num 3000] [--plot]
"""

import argparse

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve
from tqdm import tqdm

from common import BANDS, PATCH, add_common_args, band_dir

N = PATCH


class RingingSimulator:
    def __init__(self, blur, blur_ringing, lsr_gt, cfg, rng, rmax=20, edge_width=5):
        self.blur, self.blur_ringing = blur, blur_ringing
        self.cfg, self.rng = cfg, rng

        # brightness scale: typical peak of blur images and of LSR-deconvolved images
        self.M_blur = np.median(blur.max(axis=(1, 2)))
        self.M_lsr = np.median(lsr_gt.max(axis=(1, 2)))
        self.f = self.M_lsr / self.M_blur
        print(f'M_blur = {self.M_blur:.2f}, M_lsr = {self.M_lsr:.2f}, f = {self.f:.2f}')

        self.T = self._source_template(rmax) * cfg['template_scale']

        iy, ix = np.mgrid[:N, :N]
        dist = np.minimum.reduce([iy, ix, N - 1 - iy, N - 1 - ix])
        self.edge_mask = np.exp(-(dist / edge_width) ** 2)
        edge_amp = np.array([np.abs((br - b) * self.edge_mask).max() for b, br in zip(blur, blur_ringing)])
        self.edge_ok = np.nonzero(edge_amp < np.percentile(edge_amp, cfg['edge_pct']))[0]

        self.y, self.x = np.mgrid[:N, :N]

    def _source_template(self, rmax):
        n = 2 * rmax + 1
        thr = self.M_blur / 4
        stamps = []
        for b, br in zip(self.blur, self.blur_ringing):
            r = br - b
            peaks = (b == maximum_filter(b, size=31)) & (b > thr)
            for yc, xc in zip(*np.nonzero(peaks)):
                if rmax <= yc < N - rmax and rmax <= xc < N - rmax:
                    stamps.append((r[yc - rmax:yc + rmax + 1, xc - rmax:xc + rmax + 1] / b[yc, xc]).astype(np.float32))
        print(f'source-ringing template from {len(stamps)} sources')
        T = np.median(stamps, axis=0)
        yy, xx = np.mgrid[:n, :n] - rmax
        rb = np.round(np.hypot(yy, xx)).astype(int)
        prof = np.bincount(rb.ravel(), T.ravel()) / np.bincount(rb.ravel())
        T = prof[rb]
        T[rb > rmax] = 0
        return T

    def source_ringing(self, peak_map):
        """peak_map: peak flux of each source at its centre pixel, 0 elsewhere."""
        return fftconvolve(peak_map, self.T, mode='same')

    def edge_ringing(self):
        i = self.rng.choice(self.edge_ok)
        r = self.blur_ringing[i] - self.blur[i]
        return self.f * np.rot90(r * self.edge_mask, k=self.rng.integers(4))

    def make_pair(self):
        rng, cfg = self.rng, self.cfg
        galaxy = np.zeros((N, N))
        peak_map = np.zeros((N, N))
        for _ in range(rng.integers(30, 50)):
            xc, yc = rng.integers(0, N, 2)
            amp = 10 ** rng.uniform(np.log10(self.M_lsr / 20), np.log10(self.M_lsr))
            s = rng.uniform(*cfg['size_range'])
            q = rng.uniform(0.8, 1.0)
            th = rng.uniform(0, np.pi)
            dx, dy = self.x - xc, self.y - yc
            u = dx * np.cos(th) + dy * np.sin(th)
            v = -dx * np.sin(th) + dy * np.cos(th)
            galaxy += amp * np.exp(-(u ** 2 + (v / q) ** 2) / (2 * s ** 2))
            peak_map[yc, xc] += amp
        ringing = self.source_ringing(peak_map) * rng.uniform(*cfg['src_boost']) + self.edge_ringing()
        return galaxy + ringing, galaxy


def plot_checks(sim, inp, target, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for col, i in enumerate([0, len(sim.blur) // 2, -1]):
        b, br = sim.blur[i], sim.blur_ringing[i]
        real = br - b
        pred = sim.source_ringing(np.where(b == maximum_filter(b, size=5), b, 0))
        v = np.abs(real[10:-10, 10:-10]).max()
        ax[0, col].imshow(np.hstack([real, pred]), cmap='RdBu_r', vmin=-v, vmax=v)
        ax[0, col].set_title(f'patch {i}: real ringing | template prediction')
    for col, (img, t) in enumerate(zip([target, inp, inp - target], ['mock galaxy', 'with ringing', 'ringing'])):
        im = ax[1, col].imshow(img, cmap='RdBu_r')
        ax[1, col].set_title(t)
        plt.colorbar(im, ax=ax[1, col])
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    print(f'saved {path}')


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument('--num', type=int, default=3000, help='number of mock pairs')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--plot', action='store_true', help='save a diagnostic figure')
    args = p.parse_args()
    out = band_dir(args)

    blur = np.load(out / 'blur.npy')
    blur_ringing = np.load(out / 'blur_ringing.npy')
    lsr_gt = np.load(out / 'lsr_gt.npy')
    sim = RingingSimulator(blur, blur_ringing, lsr_gt, BANDS[args.band], np.random.default_rng(args.seed))

    mock = np.zeros((args.num, N, N), np.float32)
    mock_ringing = np.zeros_like(mock)
    for i in tqdm(range(args.num)):
        mock_ringing[i], mock[i] = sim.make_pair()

    np.save(out / 'mock.npy', mock)
    np.save(out / 'mock_ringing.npy', mock_ringing)
    print(f'saved mock / mock_ringing {mock.shape} to {out}')

    if args.plot:
        plot_checks(sim, mock_ringing[0], mock[0], out / 'simulate_ringing_check.png')


if __name__ == '__main__':
    main()
