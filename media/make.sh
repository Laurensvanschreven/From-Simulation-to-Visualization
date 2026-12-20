#!/bin/sh
# Renders the animated GIFs shown in the README into media/: ./media/make.sh
# Each scene is rendered as a video first (out/), then turned into a smaller GIF with ffmpeg.
cd "$(dirname "$0")/.." || exit 1
set -e
./run.sh example/make_tracks.py
# GIF settings: 12 frames per second, 720 px wide, 96 colors chosen for the whole clip; only the changed part of each
# frame is stored, which keeps the files small
F="fps=12,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
gif() {   # arguments: scene, view, start and end time [s]
  ./run.sh animate.py "$1" --view "$2" --start "$3" --end "$4"
  ffmpeg -y -loglevel error -i "out/$1_$2.mp4" -vf "$F" "media/$1_$2.gif"
}
gif cut_in behind 13.8 25.6
gif intersection fixed 18.4 29.6
gif pedestrian ahead 13.0 22.2
gif example fixed 20.0 34.0
./run.sh zoom.py intersection                     # the zoom from the map into the scene, then the scene
ffmpeg -y -loglevel error -i out/intersection_zoom.mp4 -vf "$F" media/intersection_zoom.gif
# the bicycle model: 11 s of the video, smaller still (10 fps, 640 px, 64 colors), as it has more moving detail
./run.sh bicycle/make.py
ffmpeg -y -loglevel error -ss 4 -t 11 -i bicycle/out/bicycle_model.mp4 -vf \
  "fps=10,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
  media/bicycle_model.gif
# braking and MPC (simulated with the shuttle model the first time)
./run.sh brake/make.py && ffmpeg -y -loglevel error -i brake/out/brake.mp4 -vf "$F" media/brake.gif
./run.sh mpc/make.py && ffmpeg -y -loglevel error -i mpc/out/mpc.mp4 -vf "$F" media/mpc.gif
# the MPC loop turns its camera, so the whole picture changes every frame: fewer colors, no dithering
./run.sh mpc/loop.py && ffmpeg -y -loglevel error -i mpc/out/mpc_loop.mp4 -vf \
  "fps=10,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=48:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" \
  media/mpc_loop.gif
# the moving grid's tour
./run.sh grid_anim.py tour && ffmpeg -y -loglevel error -i out/grid/tour.mp4 -vf \
  "fps=10,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
  media/grid_tour.gif
ls -lh media
