"""Shared settings and helpers for the LSR + diffusion deconvolution pipeline.

All scripts take ``--band`` (VIS1, VIS2, NIR1, NIR2), ``--data-dir`` (input FITS
images and PSFs) and ``--work-dir`` (intermediate and output products).
Products of one band are written to ``<work-dir>/<BAND>/``.
"""

from pathlib import Path

import numpy as np
import patchify
import torch
from astropy.io import fits

PATCH = 128   # patch size (pixels)
STEP = 64     # stride between patches -> 50% overlap
PSF_HALF = 64  # PSF is cropped to the central 128x128 for the patch-level operator

# File names of the inputs inside --data-dir
GT_TEMPLATE = 'ARK-{band}-EUC002419_bkgd2_GT.fits'
PSF_TEMPLATE = 'psf_stacked_{band}_norm.fits'

# Per-band settings.
#   zp            : photometric zero point (used by the gnuastro evaluation)
#   template_scale: extra gain on the radial source-ringing template
#   edge_pct      : only patches whose edge ringing is below this percentile are used
#                   as edge-ringing donors
#   size_range    : Gaussian sigma (pixels) of the mock sources
#   src_boost     : random gain applied to the source ringing of each mock image
BANDS = {
    'VIS1': dict(zp=26.848002, template_scale=1.8, edge_pct=20, size_range=(1.0, 1.5), src_boost=(1.0, 2.0)),
    'VIS2': dict(zp=28.238258, template_scale=1.8, edge_pct=30, size_range=(1.0, 1.5), src_boost=(1.0, 1.0)),
    'NIR1': dict(zp=27.695841, template_scale=2.0, edge_pct=90, size_range=(1.0, 2.3), src_boost=(1.0, 2.0)),
    'NIR2': dict(zp=27.453177, template_scale=2.0, edge_pct=50, size_range=(1.0, 2.5), src_boost=(1.0, 2.0)),
}


def add_common_args(parser):
    parser.add_argument('--band', required=True, type=str.upper, choices=list(BANDS))
    parser.add_argument('--data-dir', type=Path, default=Path('data'),
                        help='directory with the GT images and PSFs (default: data/)')
    parser.add_argument('--work-dir', type=Path, default=Path('outputs'),
                        help='directory for products (default: outputs/)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser


def band_dir(args):
    d = args.work_dir / args.band
    d.mkdir(parents=True, exist_ok=True)
    return d


def gt_path(args):
    return args.data_dir / GT_TEMPLATE.format(band=args.band)


def psf_path(args):
    return args.data_dir / PSF_TEMPLATE.format(band=args.band)


def load_gt_patches(path):
    """Cut the GT image into 128x128 patches with step 64. NaNs are set to 0."""
    img = fits.getdata(path).astype('<f4')
    p = patchify.patchify(img, (PATCH, PATCH), step=STEP)
    p = p.reshape(-1, PATCH, PATCH)
    return np.nan_to_num(p, nan=0.0)


def load_psf(path):
    """Central 128x128 crop of the PSF, normalised to unit sum."""
    psf = fits.getdata(path).astype('<f4')
    c = psf.shape[0] // 2
    psf = psf[c - PSF_HALF:c + PSF_HALF, c - PSF_HALF:c + PSF_HALF]
    return psf / psf.sum()


def lsr_physics(psf, device):
    """deepinv blur operator; physics.A_dagger(y) is the least-squares (LSR) solution."""
    import deepinv as dinv
    return dinv.physics.Blur(
        filter=torch.from_numpy(psf).float()[None, None].to(device),
        noise_model=dinv.physics.GaussianNoise(sigma=0.0),
        device=device,
    )


def lsr(physics, y, max_iter=100):
    """LSR deconvolution of a batch y (B, 1, 128, 128). The 'valid' blur operator gives a
    (128+127)^2 output, from which the central 128x128 is kept."""
    with torch.no_grad():
        x = physics.A_dagger(y, max_iter=max_iter)
    return x[:, :, PSF_HALF - 1:PSF_HALF - 1 + PATCH, PSF_HALF - 1:PSF_HALF - 1 + PATCH]


class AstroNorm:
    """asinh stretch, then a per-image min/max rescaling to [-1, 1]. Works on (B, C, H, W)."""

    def __init__(self, stretch=100.0):
        self.a = stretch
        self.stats = {}

    def normalize(self, img):
        x = torch.asinh(img / self.a)
        vmin = x.amin(dim=(1, 2, 3), keepdim=True)
        vmax = x.amax(dim=(1, 2, 3), keepdim=True)
        self.stats = {'min': vmin, 'max': vmax}
        return (x - vmin) / (vmax - vmin + 1e-8) * 2.0 - 1.0

    def denormalize(self, x):
        x = (x + 1.0) / 2.0 * (self.stats['max'] - self.stats['min']) + self.stats['min']
        return torch.sinh(x) * self.a


def build_model():
    """Conditional DDPM UNet: input = [noisy image, LSR image with ringing], output = noise."""
    from diffusers import UNet2DModel
    return UNet2DModel(
        sample_size=PATCH,
        in_channels=2,
        out_channels=1,
        layers_per_block=2,
        block_out_channels=(128, 256, 256, 512),
        down_block_types=('DownBlock2D', 'DownBlock2D', 'DownBlock2D', 'AttnDownBlock2D'),
        up_block_types=('AttnUpBlock2D', 'UpBlock2D', 'UpBlock2D', 'UpBlock2D'),
    )


def load_model(path, device):
    """Load a checkpoint saved either as a state_dict (train.py) or as a whole model."""
    obj = torch.load(path, map_location=device, weights_only=False)
    if isinstance(obj, dict):
        model = build_model()
        model.load_state_dict(obj)
    else:
        model = obj
    return model.to(device)
