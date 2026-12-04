#!/bin/bash
# Evaluate the Tukey-stitched deblurred images with gnuastro (completeness, purity,
# distance to nearest neighbour), using evaluate_deconv.sh.
# Results go to <WORK_DIR>/<BAND>/gnuastro/.
#
# Usage: run_gnuastro.sh              (all four bands)
#        run_gnuastro.sh VIS1         (one band)
#
# The paths below can also be set as environment variables.
#
# Note: CFITSIO interprets parentheses in file names (e.g. "dir(new)/x.fits") as
# extended syntax; keep such characters out of the paths below.

GNUASTRO_BIN="${GNUASTRO_BIN:-/path/to/envs/gnuastro_env/bin}"   # gnuastro >= 0.24
DATA_DIR="${DATA_DIR:-/path/to/Deconvolution_ARRAKIHS/data}"
WORK_DIR="${WORK_DIR:-/path/to/Deconvolution_ARRAKIHS/outputs}"

export PATH="$GNUASTRO_BIN:$PATH"
eval_sh="$(cd "$(dirname "$0")" && pwd)/evaluate_deconv.sh"

declare -A zp=( [VIS1]=26.848002 [VIS2]=28.238258 [NIR1]=27.695841 [NIR2]=27.453177 )

run_one() {
    local band=$1
    local d="$WORK_DIR/$band"
    # args: outdir  GT  observed  deconvolved  ZP  GT_hdu  observed_hdu  deconvolved_hdu
    bash "$eval_sh" "$d/gnuastro" \
         "$DATA_DIR/ARK-$band-EUC002419_bkgd2_GT.fits" \
         "$d/observed.fits" \
         "$d/deblur_tukey.fits" \
         "${zp[$band]}" 1 0 1
}

bands="${*:-VIS1 VIS2 NIR1 NIR2}"
for band in $bands; do
    log="$WORK_DIR/$band/gnuastro.log"
    mkdir -p "$WORK_DIR/$band"
    run_one "$band" > "$log" 2>&1 && echo "$band: done" || echo "$band: FAILED (see $log)"
done
