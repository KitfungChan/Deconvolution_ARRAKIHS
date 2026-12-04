#!/bin/bash
# HTCondor job: inference + Tukey stitching for one band.
# Usage: run_inference.sh <band>      (band = VIS1 / VIS2 / NIR1 / NIR2)
#
# Edit the four paths below for your system (or set them as environment variables).

BAND="$1"
REPO_DIR="${REPO_DIR:-/path/to/Deconvolution_ARRAKIHS}"  # this repository
PYTHON="${PYTHON:-/path/to/envs/denoise/bin/python}"      # python of the environment in requirements.txt
DATA_DIR="${DATA_DIR:-$REPO_DIR/data}"                    # GT FITS + PSFs
WORK_DIR="${WORK_DIR:-$REPO_DIR/outputs}"                 # checkpoints and products (<WORK_DIR>/<BAND>/)

cd "$REPO_DIR" || exit 1

echo "Band: $BAND   Host: $(hostname)   Start: $(date)"
nvidia-smi 2>/dev/null

"$PYTHON" -u inference.py --band "$BAND" --data-dir "$DATA_DIR" --work-dir "$WORK_DIR" || exit $?
"$PYTHON" -u stitch_tukey.py --band "$BAND" --data-dir "$DATA_DIR" --work-dir "$WORK_DIR"
status=$?

echo "End: $(date), exit code: $status"
exit $status
