#!/usr/bin/env python
"""Step 3: train the conditional diffusion model that removes LSR ringing.

Training set (all normalised with AstroNorm):
  - over-blur pairs from prepare_data.py, patches [n_mock:]   (blur_ringing -> blur)
  - mock pairs from simulate_ringing.py, first n_mock         (mock_ringing -> mock)

The UNet predicts the DDPM noise from [x_t, ringing image]. A checkpoint
(state_dict) is written to <work-dir>/<BAND>/model.pth every --save-every epochs.

Usage:
  python train.py --band VIS1 [--epochs 250] [--resume outputs/VIS1/model.pth]
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler
from torch.utils.data import DataLoader, TensorDataset

from common import AstroNorm, add_common_args, band_dir, build_model, load_model


def to_norm_tensor(arr, norm, chunk=1024):
    out = []
    for s in range(0, len(arr), chunk):
        x = torch.from_numpy(np.array(arr[s:s + chunk], dtype=np.float32)).unsqueeze(1)
        out.append(norm.normalize(x))
    return torch.cat(out)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument('--epochs', type=int, default=250)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--n-mock', type=int, default=3000, help='number of mock pairs used (and of blur pairs dropped)')
    p.add_argument('--save-every', type=int, default=5)
    p.add_argument('--resume', default=None, help='checkpoint to continue from')
    p.add_argument('--out', default=None, help='output checkpoint (default: <work-dir>/<BAND>/model.pth)')
    args = p.parse_args()
    d = band_dir(args)
    out = args.out or d / 'model.pth'

    norm = AstroNorm(stretch=100.0)
    k = args.n_mock
    clean = torch.cat([to_norm_tensor(np.load(d / 'blur.npy', mmap_mode='r')[k:], norm),
                       to_norm_tensor(np.load(d / 'mock.npy', mmap_mode='r')[:k], norm)])
    ringing = torch.cat([to_norm_tensor(np.load(d / 'blur_ringing.npy', mmap_mode='r')[k:], norm),
                         to_norm_tensor(np.load(d / 'mock_ringing.npy', mmap_mode='r')[:k], norm)])
    print(f'{args.band}: training set {tuple(clean.shape)}')
    loader = DataLoader(TensorDataset(clean, ringing), batch_size=args.batch_size, shuffle=True)

    model = load_model(args.resume, args.device) if args.resume else build_model().to(args.device)
    model.train()
    scheduler = DDPMScheduler(num_train_timesteps=1000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        total, nb = 0.0, 0
        for x0, cond in loader:
            x0, cond = x0.to(args.device), cond.to(args.device)
            noise = torch.randn_like(x0)
            t = torch.randint(0, scheduler.config.num_train_timesteps, (x0.shape[0],), device=args.device)
            xt = scheduler.add_noise(x0, noise, t)
            loss = F.mse_loss(model(torch.cat([xt, cond], dim=1), t).sample, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            nb += 1
        print(f'epoch {epoch + 1}/{args.epochs}  loss {total / nb:.6f}', flush=True)
        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
            torch.save(model.state_dict(), out)
            print(f'saved {out}', flush=True)


if __name__ == '__main__':
    main()
