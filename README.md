# Deconvolution_ARRAKIHS

This repository contains the code associated with the paper: "ARRAKIHS preparation: a hybrid LSR-diffusion image deconvolution framework" (Chen et al., in prep.). It implements the training pipelines for the diffusion model, and includes evaluation scripts for the completeness, purity and Distance to nearest neighbor. The figures/ folder contains the Jupyter notebooks used to generate all figures in the paper.

## Method in short

Images are processed in 128×128 patches with 50% overlap (step 64).

1. **LSR**: each observed patch is deconvolved with a least-squares solution (`deepinv` `Blur.A_dagger`, 100 iterations). This restores resolution but adds ringing around sources and along the patch borders.
2. **Diffusion deringing**: a conditional DDPM (UNet, 1000 steps) takes the LSR image as a condition and samples a ringing-free image.
3. **Stitching**: patches are blended back into a full frame with 2D Tukey weights.

There is no ringing-free ground truth for the LSR output of real data, so the model is trained on two kinds of pairs:

- **Over-blur pairs**: the ground truth (GT) is convolved with the PSF (*blur*), and convolved once more (*over-blur*). LSR of the over-blur gives *blur + ringing*. Target = blur, input = blur + ringing.
- **Mock pairs**: compact sources whose brightness matches LSR images of the real data, with ringing painted on from templates measured on the over-blur pairs: a radial template around each source plus real patch-border ringing.

## Files

| Step | File | What it does |
|---|---|---|
| 1 | `prepare_data.py` | GT FITS → patches → blur / over-blur → LSR. Writes `blur.npy`, `blur_ringing.npy`, `lsr_gt.npy` and the full-frame observed coadd `observed.fits`. |
| 2 | `simulate_ringing.py` | Builds the ringing templates and simulates mock pairs: `mock.npy`, `mock_ringing.npy`. `--plot` saves a check figure. |
| 3 | `train.py` | Trains the conditional DDPM on over-blur pairs + mock pairs and writes `model.pth`. |
| 4 | `inference.py` | GT patch ⊗ PSF → LSR → diffusion for every patch. Writes `deblur_patches.npy`. |
| 4 | `stitch_tukey.py` | Stitches the patches with Tukey weights (α = 0.5). Writes `deblur_tukey.fits`. |
| 4 | `htc/run_inference.sh`, `htc/inference.sub` | HTCondor job running inference + stitching, one GPU job per band. |
| 5 | `evaluation/run_gnuastro.sh` | Runs `evaluate_deconv.sh` on the stitched image of each band. |
| 5 | `evaluation/evaluate_deconv.sh` | gnuastro clump segmentation of GT / observed / deconvolved images, catalogue matching, and nearest-neighbour statistics. |
| – | `common.py` | Band settings (zero points, simulation parameters), patching, PSF, LSR operator, normalisation, UNet definition. |

## Installation

```bash
pip install -r requirements.txt
conda install -c conda-forge gnuastro   # only for the evaluation
```

## Data

Put the inputs of each band (`VIS1`, `VIS2`, `NIR1`, `NIR2`) in `data/`:

```
data/ARK-<BAND>-EUC002419_bkgd2_GT.fits   # ground-truth image
data/psf_stacked_<BAND>_norm.fits         # PSF
```

All products of a band are written to `outputs/<BAND>/`. Use `--data-dir` and `--work-dir` to change these locations.

## Usage

Example for one band:

```bash
python prepare_data.py     --band VIS1            # 1. patches, over-blur, LSR, observed coadd
python simulate_ringing.py --band VIS1 --plot     # 2. mock ringing pairs
python train.py            --band VIS1            # 3. train (250 epochs, lr 1e-5, batch 16)
python inference.py        --band VIS1            # 4. deconvolve all patches
python stitch_tukey.py     --band VIS1            #    stitch -> outputs/VIS1/deblur_tukey.fits
```

To fine-tune an existing model, use `python train.py --band NIR1 --resume outputs/NIR1/model.pth --out outputs/NIR1/model_ft.pth`. Then pass that checkpoint to `inference.py --model ...`. Checkpoints saved as a whole `torch.save(model)` object can be loaded as well.

### Inference on HTCondor

Inference of a full band (≈9000 patches × 1000 DDPM steps) takes about 17 h on one L40S GPU. Edit the paths at the top of `htc/run_inference.sh`, then:

```bash
cd htc && mkdir -p logs
condor_submit inference.sub        # one job per band: inference + Tukey stitching
```

`inference.sub` contains PIC-specific settings (`+flavour`, node `requirements`). Adapt them to your cluster.

### Evaluation with gnuastro

```bash
GNUASTRO_BIN=/path/to/gnuastro/bin DATA_DIR=data WORK_DIR=outputs \
    bash evaluation/run_gnuastro.sh            # all bands, or e.g. "... run_gnuastro.sh NIR1"
```

Results are written to `outputs/<BAND>/gnuastro/`. `confusion-limit-normalized.fits` holds the nearest-neighbour histograms. Its header keys `CNLGT`, `CNLOBS`, `CNLDEC` and `CNLDECTR` hold the median nearest-neighbour distance (arcsec) for the GT, observed, deconvolved and matched-deconvolved catalogues. CFITSIO treats parentheses in paths as special syntax, so keep the data in directories without `(`/`)`.

## Band-specific settings

Set in `common.py` (`BANDS`):

| Band | ZP | template gain | edge-ringing donors (percentile) | mock source σ (pix) | source-ringing gain |
|---|---|---|---|---|---|
| VIS1 | 26.848 | 1.8 | < 20 | 1.0–1.5 | U(1, 2) |
| VIS2 | 28.238 | 1.8 | < 30 | 1.0–1.5 | 1 |
| NIR1 | 27.696 | 2.0 | < 90 | 1.0–2.3 | U(1, 2) |
| NIR2 | 27.453 | 2.0 | < 50 | 1.0–2.5 | U(1, 2) |

The template gain and the percentile were tuned by eye per band, so that the template prediction matches the real ringing in the `--plot` check figure.

## Notes

- `prepare_data.py` runs LSR in batches (`--batch-size 64`). The `deepinv` solver uses one stopping criterion for the whole batch, so results differ from patch-by-patch LSR at the ~1% level. Use `--batch-size 1` to reproduce the patch-by-patch training pairs exactly (slower).
- Trained weights (~290 MB per band) are not stored in this repository.
