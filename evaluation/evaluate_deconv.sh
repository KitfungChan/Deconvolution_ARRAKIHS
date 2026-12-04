#!/usr/bin/env bash
# Catalogue-level evaluation of a deconvolved image against the ground truth.
# Clumps are segmented on the GT, observed and deconvolved images, deconvolved clumps are
# matched to GT clumps, and nearest-neighbour distance histograms are written to
# <outdir>/confusion-limit-normalized.fits.
#
# Usage: evaluate_deconv.sh <outdir> <GT.fits> <observed.fits> <deconvolved.fits> <ZP> [GT_hdu] [obs_hdu] [dec_hdu]

set -e

zp=$5
# Optional: HDU of each input image (default 0)
gthdu=${6:-0}
obshdu=${7:-0}
dechdu=${8:-0}
bdir=$1
deconv=$4
observed=$3
groundtruth=$2

if [ "x$bdir" = x ]; then
    echo "$0: first argument (location of build directory) is missing"
    exit 1
fi
if [ "x$groundtruth" = x ]; then
    echo "$0: second argument (ground truth image) is missing"
    exit 1
fi
if [ "x$observed" = x ]; then
    echo "$0: third argument (observed coadded image) is missing"
    exit 1
fi
if [ "x$deconv" = x ]; then
    echo "$0: fourth argument (deconvolved image) is missing"
    exit 1
fi
if [ "x$zp" = x ]; then
    echo "$0: fifth argument (zero point of images) is missing"
    exit 1
fi

if ! [ -d "$bdir" ]; then
    mkdir -p "$bdir"
else
    rm -f "$bdir"/*
fi

flterr=1e-6
#flterr=1e-3
cols="--max-val-x --max-val-y --ra --dec --magnitude --area"

# Ground truth
gt=$bdir/gt.fits
# Copy to a local file so that the image is always in HDU 1
astarithmetic "$groundtruth" -h"$gthdu" -o"$gt"
groundtruth=$gt

gdet=$bdir/gt-det.fits
if ! [ -f "$gdet" ]; then
    astarithmetic "$groundtruth" -h1 1 constant -o"$gdet"
fi

gseg=$bdir/gt-seg.fits
gsegcheck=$(echo "$gseg" | sed -e 's|.fits|_segcheck.fits|')
if ! [ -f "$gsegcheck" ]; then
    astsegment "$groundtruth" -h1 --detection="$gdet" --dhdu=1 --std=1 \
               --kernel=none --clumpsnthresh=1e-6 --checksegmentation \
               --snminarea=5 --keepmaxnearriver --noobjects --output="$gseg"
fi

gclumps=$bdir/gt-clumps.fits
if ! [ -f "$gclumps" ]; then
    astarithmetic "$gsegcheck" -hDET_CLUMPS_TRUE 0 gt \
                  2 connected-components --output="$gclumps"
fi

gobjs=$bdir/gt-objects.fits
if ! [ -f "$gobjs" ]; then
    astarithmetic "$gclumps" 0 gt 2 dilate -o"$gobjs"
fi

gcat=$bdir/gt-cat.fits
if ! [ -f "$gcat" ]; then
    astmkcatalog "$gobjs" -h1 --valuesfile="$groundtruth" --valueshdu=1 \
                 --clumpsfile="$gclumps" --clumpshdu=1 $cols --instd=1 \
                 --zeropoint="$zp" --clumpscat --cnl-check --meta-measure \
                 --output="$gcat"
fi

# Observed image
obs=$bdir/obs.fits
# Some observed images have no WCS: take it from the GT
astarithmetic "$observed" -h"$obshdu" --wcsfile="$gt" --wcshdu=1 -o"$obs"
observed=$obs

odet=$bdir/obs-det.fits
if ! [ -f "$odet" ]; then
    astarithmetic "$observed" -h1 0 gt -o"$odet"
fi

oseg=$bdir/obs-seg.fits
osegcheck=$(echo "$oseg" | sed -e 's|.fits|_segcheck.fits|')
if ! [ -f "$osegcheck" ]; then
    astsegment "$observed" -h1 --detection="$odet" --dhdu=1 --std=1 \
               --kernel=none --clumpsnthresh=1e-6 --checksegmentation \
               --snminarea=5 --keepmaxnearriver --noobjects --output="$oseg"
fi

oclumps=$bdir/obs-clumps.fits
if ! [ -f "$oclumps" ]; then
    astarithmetic "$osegcheck" -hDET_CLUMPS_TRUE 0 gt \
                  2 connected-components --output="$oclumps"
fi

oobjs=$bdir/obs-objects.fits
if ! [ -f "$oobjs" ]; then
    astarithmetic "$oclumps" 0 gt 2 dilate -o"$oobjs"
fi

ocat=$bdir/obs-cat.fits
if ! [ -f "$ocat" ]; then
    astmkcatalog "$oobjs" -h1 --valuesfile="$observed" --valueshdu=1 \
                 --clumpsfile="$oclumps" --clumpshdu=1 $cols --instd=1 \
                 --zeropoint="$zp" --clumpscat --cnl-check --meta-measure \
                 --output="$ocat"
fi

# Deconvolved image
decraw=$bdir/dec.fits
ln -sf "$(realpath "$deconv")" "$decraw"

dec=$bdir/deconvolved.fits
if ! [ -f "$dec" ]; then
    astarithmetic "$deconv" -h"$dechdu" --wcsfile="$gt" --wcshdu=1 -o"$dec"
fi

nonegart=$bdir/dec-no-negative-artifacts.fits
if ! [ -f "$nonegart" ]; then
    astarithmetic "$dec" set-i \
                  i i -"$flterr" lt 2 dilate 2 dilate nan where \
                  --output="$nonegart"
fi

ddet=$bdir/dec-detections.fits
if ! [ -f "$ddet" ]; then
    astarithmetic "$nonegart" "$flterr" gt 2 dilate -o"$ddet"
fi

dseg=$bdir/dec-seg.fits
dsegcheck=$(echo "$dseg" | sed -e 's|.fits|_segcheck.fits|')
if ! [ -f "$dsegcheck" ]; then
    astsegment "$dec" -h1 --detection="$ddet" --dhdu=1 --std=1 --kernel=none \
               --clumpsnthresh=1e-6 --snminarea=5 --noobjects --checksegmentation \
               --output="$dseg"
fi

dclumps=$bdir/dec-clumps.fits
if ! [ -f "$dclumps" ]; then
    astarithmetic "$dsegcheck" -hDET_CLUMPS_ALL 0 gt \
                  2 connected-components --output="$dclumps"
fi

dobjs=$bdir/dec-objects.fits
if ! [ -f "$dobjs" ]; then
    astarithmetic "$dclumps" 0 gt 2 dilate -o"$dobjs"
fi

dcat=$bdir/dec-cat.fits
if ! [ -f "$dcat" ]; then
    astmkcatalog "$dobjs" -h1 --valuesfile="$dec" --valueshdu=1 \
                 --clumpsfile="$dclumps" --clumpshdu=1 $cols \
                 --meta-measure --instd=1 --zeropoint="$zp" \
                 --clumpscat --cnl-check --output="$dcat"
fi

# Match deconvolved vs ground truth
dtrue=$bdir/dec-true.fits
if ! [ -f "$dtrue" ]; then
    dwdist=$(echo "$dtrue" | sed -e 's|.fits|-dist.fits|')
    dwmatch=$(echo "$dtrue" | sed -e 's|.fits|-matched.fits|')

    asttable "$dcat" -hCLUMPS --catcolumnfile="$dcat" --output="$dwdist" \
             --catcolumnhdu=CONFUSION-LIMIT --catcolumns=DISTANCE_WCS

    astmatch "$dwdist" --ccol2=MAX_VAL_X,MAX_VAL_Y --hdu=1 --aperture=3 \
             "$gcat" --ccol1=MAX_VAL_X,MAX_VAL_Y --hdu2=CLUMPS \
             --outcols=bMAX_VAL_X,bMAX_VAL_Y,aDISTANCE_WCS,bMAGNITUDE,aMAGNITUDE \
             --output="$dwmatch"

    asttable "$dwmatch" -o"$dtrue" -c1,2,3,4,5 \
             -c'arith $4 $5 -' \
             --colmetadata=1,MAX_VAL_X,pix,"X coordinate of matched ground-truth clump peak" \
             --colmetadata=2,MAX_VAL_Y,pix,"Y coordinate of matched ground-truth clump peak" \
             --colmetadata=3,DISTANCE_WCS,arcsec,"Distance to nearest neighbor" \
             --colmetadata=4,MAG-TRUE,log,"Magnitude on ground-truth." \
             --colmetadata=5,MAG-DECONV,log,"Magnitude on deconvolved image." \
             --colmetadata=6,MAG-TRUE-DECONV,log,"Difference in magnitude"

    rm -f "$dwmatch" "$dwdist"
fi

# Analysis
cnlnorm=$bdir/confusion-limit-normalized.fits
if ! [ -f "$cnlnorm" ]; then
    gnorm=$bdir/gt-normalized.fits
    onorm=$bdir/obs-normalized.fits
    dnorm=$bdir/dec-normalized.fits
    dtnorm=$bdir/dec-true-normalized.fits

    statopts="--histogram --greaterequal=0 --lessthan=20"
    statopts="$statopts -cDISTANCE_WCS --normalize --numbins=200"

    aststatistics "$ocat"  -hCONFUSION-LIMIT $statopts -o"$onorm"
    aststatistics "$gcat"  -hCONFUSION-LIMIT $statopts -o"$gnorm"
    aststatistics "$dcat"  -hCONFUSION-LIMIT $statopts -o"$dnorm"
    aststatistics "$dtrue" -h1               $statopts -o"$dtnorm"

    asttable --catcolumnfile="$onorm"  --catcolumnhdu=1 \
             --catcolumnfile="$dnorm"  --catcolumnhdu=1 \
             "$gnorm" \
             --catcolumnfile="$dtnorm" --catcolumnhdu=1 --catcolumns=2 \
             --colmetadata=1,DistNearstNgb,arcsec,"Distance to nearest neighbor" \
             --colmetadata=2,GroundTruth,frac,"Normalized histogram for ground truth" \
             --colmetadata=3,Observed,frac,"Normalized histogram for observed" \
             --colmetadata=4,Deconvolved,frac,"Normalized histogram for deconvolved" \
             --colmetadata=5,Deconvolved-true,frac,"Normalized histogram for true deconvolved" \
             --output="$cnlnorm"

    # This MakeCatalog version does not write CNLP50W: use the median of DISTANCE_WCS
    ocnl=$(aststatistics "$ocat" -hCONFUSION-LIMIT -cDISTANCE_WCS --median)
    dcnl=$(aststatistics "$dcat" -hCONFUSION-LIMIT -cDISTANCE_WCS --median)
    gcnl=$(aststatistics "$gcat" -hCONFUSION-LIMIT -cDISTANCE_WCS --median)
    dtcnl=$(aststatistics "$dtrue" -h1 --column=DISTANCE_WCS --median)

    astfits "$cnlnorm" --hdu=0 \
            --write=/,"Confusion limit of each table" \
            --write=CNLGT,"$gcnl","Median of ground-truth nearest ngbs",arcsec \
            --write=CNLOBS,"$ocnl","Median of observed nearest ngbs",arcsec \
            --write=CNLDEC,"$dcnl","Median of deconvolved nearest ngbs",arcsec \
            --write=CNLDECTR,"$dtcnl","Median of true-deconvolved nearest ngbs",arcsec

    rm -f "$gnorm" "$onorm" "$dnorm" "$dtnorm"
fi
