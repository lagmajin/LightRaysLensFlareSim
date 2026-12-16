#!/usr/bin/env bash
# Render four matching shots with a shared camera, exposure and seed.
set -eu
hdr=${1:?Usage: bash compare_wear.sh bridge.hdr new-output-directory}
out=${2:?Provide a new output directory}
mkdir "$out"
for mode in clean dirt scratches both; do
    dirt=0
    scratches=0
    case "$mode" in
        dirt) dirt=1 ;;
        scratches) scratches=1 ;;
        both) dirt=1; scratches=1 ;;
    esac
    python sunlight.py "$hdr" "$out/$mode.mp4" --gain 10 --scatter .004 --shutter 90 \
        --dirt "$dirt" --scratches "$scratches" --seed 881
done
ffmpeg -v error -n -i "$out/clean.mp4" -i "$out/dirt.mp4" \
  -i "$out/scratches.mp4" -i "$out/both.mp4" -filter_complex "
[0:v]drawtext=text=CLEAN:x=24:y=24:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8[a];
[1:v]drawtext=text=DIRT:x=24:y=24:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8[b];
[2:v]drawtext=text=SCRATCHES:x=24:y=24:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8[c];
[3:v]drawtext=text=BOTH:x=24:y=24:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8[d];
[a][b]hstack[top];[c][d]hstack[bottom];[top][bottom]vstack" \
  -crf 15 -pix_fmt yuv420p -movflags +faststart "$out/comparison.mp4"
