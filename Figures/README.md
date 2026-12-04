# Figures

Jupyter notebooks that produce the figures of the paper draft. The table lists each figure by its file name in the draft, in the order it appears.

| Figure file | Content | Notebook |
|---|---|---|
| `diff_train.pdf` | Construction of the training pairs (diagram) | – (not made with a notebook) |
| `LSR_difussion_example.pdf` | Coadd, LSR, and LSR-diffusion example | `lsr_diffusion_examples.ipynb` |
| `Baselines.pdf` | Deconvolution with the baseline methods | `baselines.ipynb` |
| `Baselines_std.pdf` | Robust std of residuals for each method | `baselines_std.ipynb` |
| `counts.pdf` | Magnitude distribution of detected sources | `photometry_completeness_purity.ipynb` |
| `GT-dec.pdf` | Photometric accuracy, LSR-diffusion vs RL | `photometry_completeness_purity.ipynb` |
| `FDR.pdf` | False discovery rate vs magnitude | `photometry_completeness_purity.ipynb` |
| `completeness.pdf` | Completeness vs magnitude | `photometry_completeness_purity.ipynb` |
| `confusionlimit.pdf` | Nearest-neighbour distance distribution | `confusion_limit.ipynb` |
| `psf_robustness.pdf` | Residual std / mean vs PSF size and shape | `psf_robustness.ipynb` |
| `psf_residual_maps.pdf` | Residual maps for different PSFs | `psf_robustness.ipynb` |
| `mock_coadd.pdf` | Ablation of the training strategies | `training_ablation.ipynb` |
| `ringing_template.pdf` | Observed vs predicted source ringing (NIR1) | `ringing_template.ipynb` |
| `mock.pdf` | Mock galaxy with edge and source ringing | `mock_galaxy.ipynb` |
| `LSR_difussion_example2.pdf` | Another deconvolution example | `lsr_diffusion_examples.ipynb` |
| `brightgalaxy.pdf` | Masks for bright galaxies | `bright_galaxy_masks.ipynb` |
| `bins.pdf` | Spatial maps of completeness and purity | `photometry_completeness_purity.ipynb` |
| `correlation_map.pdf` | Completeness–purity cross-correlation | `photometry_completeness_purity.ipynb` |
| `multiplebands.pdf` | Magnitude distributions for NIR2, VIS1, VIS2 | `multiple_bands_counts.ipynb` |
| `multiexample.pdf` | Example cutouts in NIR2, VIS1, VIS2 | `multiple_bands_examples.ipynb` |
| `unmatched_dis.pdf` | Matched vs unmatched detections (NIR2) | `unmatched_detections.ipynb` |
| `unmatched.pdf` | Examples of unmatched detections | `unmatched_detections.ipynb` |

The notebooks read the simulation products (FITS images, gnuastro catalogues, `.npy` patch arrays) from absolute paths on the PIC cluster. Change these paths to your own outputs (see the main README) before running them. Some `plt.savefig` lines are commented out; uncomment them to write the PDF files.
