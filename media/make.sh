#!/bin/sh
# renders the GIFs of the README into media/: ./media/make.sh
cd "$(dirname "$0")/.." || exit 1
set -e
./run.sh example/make_tracks.py
F="fps=12,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
gif() {   # scene, view, start, end: a 720 px GIF at 12 fps
  ./run.sh animate.py "$1" --view "$2" --start "$3" --end "$4"
  ffmpeg -y -loglevel error -i "out/$1_$2.mp4" -vf "$F" "media/$1_$2.gif"
}
gif cut_in behind 13.8 25.6
gif intersection fixed 18.4 29.6
gif pedestrian ahead 13.0 22.2
gif example fixed 20.0 34.0
./run.sh bicycle/make.py
ffmpeg -y -loglevel error -ss 4 -t 11 -i bicycle/out/bicycle_model.mp4 -vf \
  "fps=10,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
  media/bicycle_model.gif
ls -lh media
