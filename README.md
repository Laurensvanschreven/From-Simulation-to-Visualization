# From Simulation to Visualization

This repository presents the workflow I developed to create 3D animations for a recent presentation. My goal was to communicate complex concepts and visualize abstract data in an intuitive and engaging way, making them more accessible to less technical audiences.

Although originally developed to visualize automated shuttle behaviour, the workflow can be adapted to other use cases, particularly for communicating simulation results, experimental data, or dynamic processes. In my case, the animations were primarily built from detailed map data and recorded vehicle trajectories.

The workflow was built around an existing dataset: recorded test drives of an automated shuttle and a detailed map of the test site, read through the code of an earlier project. The examples in this repository show it working on that data.

The README below explains how the workflow is structured, how the scenes are generated, and how you can adapt it to your own data. Feel free to use, modify, and extend the workflow for your own projects.

If you use this workflow or animations made with it in a publication, presentation or course, please cite this repository (see `CITATION.cff`).

## Results

A shuttle with a car cutting in, followed from behind:

![cut-in](media/cut_in_behind.gif)

| Intersection, fixed view | Pedestrian crossing, from ahead |
|---|---|
| ![intersection](media/intersection_fixed.gif) | ![pedestrian](media/pedestrian_ahead.gif) |

A zoom from the whole map into a scene (`zoom.py`): the flat map, the dissolve into 3D, and the camera tilting into the scene:

![zoom](media/intersection_zoom.gif)

The kinematic bicycle model, as a diagram and on the 3D shuttle driving the same turns:

![bicycle model](media/bicycle_model.gif)

Three road users from CSV files (`example`):

![example](media/example_fixed.gif)

All twelve scenario types of the recordings as a moving grid, with a tour through three of them (`grid_anim.py`):

![grid tour](media/grid_tour.gif)

Simulation against reality: the shuttle model driving a recorded pedestrian crossing (solid), with the real shuttle as a see-through ghost (`compare/make.py`):

![simulation against the real shuttle](media/compare.gif)

Model predictive control (MPC): the shuttle model's own plans, drawn out and applied in a loop on a grid (`mpc/loop.py`):

![mpc loop](media/mpc_loop.gif)

The GIFs are rendered by `media/make.sh`.

## What it does

It renders road users driving over a map as an isometric 3D scene, as stills or videos.

1. **Road.** The map's lanes, curbs and walkways (GeoJSON) and its markings, signs and traffic lights (OpenDRIVE) become a 3D block of road: asphalt, tiled walkways, curbs, grass, painted lines. Only the block around the scene is built (`scene.py`, `ground.py`, `grass.py`, `stencils.py`, `props.py`).
2. **Road users.** Each road user is a track (positions over time) and a model (3D parts). Any number of them can share a scene (`road_users.py`).
3. **Models.** The models are generated in code, with no model files. A body is the intersection of its side, top and front outlines, with rounded edges, meshed as a surface. Windows, lamps and wheels are added on top (`vehicles.py`). Bodies pitch when braking and accelerating (`tilt.py`).
4. **Frame.** For every moment, the road users, their shadows and wheel trails are placed, and props pop up as they enter the block (`view.py`).
5. **Video.** Frames are rendered in parallel and joined with ffmpeg (`animate.py`). `zoom.py` adds a zoom from the whole map into the scene.

There are two camera views:
- **Fixed:** a still block of the map.
- **Following:** the block moves with the first road user, the subject, seen from `behind` or `ahead`.

## Libraries

- [PyVista](https://pyvista.org) (VTK): meshes, the vehicle surfaces from their distance fields, off-screen rendering
- [Shapely](https://shapely.readthedocs.io): the 2D geometry of the road, walkways, grass, markings and shadows
- [NumPy](https://numpy.org) and [SciPy](https://scipy.org): tracks, body pitch (smoothing) and finding a body's surface to lay its lamps and other parts on
- [Matplotlib](https://matplotlib.org): the outlines of the letters painted on the road
- [Pillow](https://python-pillow.org): frames and the flat map of the zoom
- [ffmpeg](https://ffmpeg.org): frames to video
- [Blender](https://www.blender.org) (optional): ray-traced stills with Cycles, run as the Python package `bpy`
- the tree models (OBJ) are read by a small reader of its own (`props.read_obj`)

## Setup

Developed and tested on macOS (Apple silicon). The Python code should run on Linux and Windows too, but that is untested; the optional Blender renderer uses the Apple GPU (see `blender/render.py` to change that).

You need [uv](https://docs.astral.sh/uv/) and [ffmpeg](https://ffmpeg.org). The road is read through the code of the [shuttle model](https://github.com/Laurensvanschreven/From-Proving-Ground-to-Simulation-A-Two-Dimensional-Behavior-Model-of-an-Automated-Shuttle), so that repository and its data sit next to this one.

1. Create a folder for everything, for example `workspace/`, and clone both repositories into it:

   ```bash
   mkdir workspace
   cd workspace
   git clone https://github.com/Laurensvanschreven/From-Simulation-to-Visualization.git
   git clone https://github.com/Laurensvanschreven/From-Proving-Ground-to-Simulation-A-Two-Dimensional-Behavior-Model-of-an-Automated-Shuttle.git
   ```

2. Set up the shuttle model as its README describes: download the JRC data and the BME map into `workspace/` (step 2), install it (step 3) and build its caches (step 4).

The workspace then looks like this:

```text
workspace/
├── From-Simulation-to-Visualization/     # this repository
│   ├── run.sh                            # runs any script: ./run.sh <script> ...
│   ├── scenes.py                         # the scenes, by name
│   ├── assets/
│   │   ├── trees/                        # tree models (OBJ)
│   │   └── models/                       # the vehicles and props as OBJ files
│   ├── example/                          # road users from CSV files
│   ├── bicycle/                          # the bicycle model animation
│   ├── mpc/                              # the MPC animations
│   ├── brake/                            # the emergency braking animation
│   ├── compare/                          # simulation against the real shuttle
│   ├── grid.py, grid_anim.py             # all scenario types as a grid, still and moving
│   ├── blender/                          # optional ray-traced stills
│   └── out/                              # renders appear here
├── From-Proving-Ground-to-Simulation-A-Two-Dimensional-Behavior-Model-of-an-Automated-Shuttle/
│   └── cache/                            # built in step 2
├── JRC_shuttle_scenario_v2/              # recordings
│   ├── cut_in/
│   └── ...
└── SmartCity_SC/                         # map
    └── UTM33N_EPSG_25833/
        ├── SC_ODR14-250225_V01.geojson
        └── SC_ODR14-250225_V01.xodr
```

`run.sh` installs everything a script needs in a temporary environment and runs it, so nothing else has to be installed. If the shuttle model is somewhere else, set `SHUTTLE_REPO` to its folder.

## Examples

```sh
./run.sh still.py cut_in 20             # one frame  -> out/still_cut_in_20s.png
./run.sh animate.py cut_in              # the video  -> out/cut_in.mp4
./run.sh animate.py cut_in --view fixed # another view
./run.sh zoom.py intersection           # zoom from the map into the scene, then the scene
```

The scenes are listed in `scenes.py`: `cut_in`, `cut_in_087`, `intersection` and `pedestrian` come from JRC recordings.

`example` uses tracks from CSV files, with three road users:

```sh
./run.sh example/make_tracks.py         # writes example/tracks/*.csv
./run.sh animate.py example
```

`bicycle/` explains the kinematic bicycle model: on the left the model as a diagram with its symbols, on the right the 3D shuttle driving the same drive, its wheels steered the way they roll, with the turning center and its lines on the ground. The drive is made up and integrated with the model's equations, so it needs no recordings and no map. The parameters and the drive (steering and speed over time) are in `bicycle/bike.py`.

```sh
./run.sh bicycle/make.py                # the video  -> bicycle/out/bicycle_model.mp4
./run.sh bicycle/make.py 9.5 26         # frames at those times
```

`grid.py` picks one run and one moment for each of the twelve scenario types in the recordings and shows them as a grid of stills. `grid_anim.py` makes the grid move: every tile loops its own run, and a camera tour zooms into three examples, which then play full screen.

```sh
./run.sh grid.py                        # the still grid  -> out/grid_block.png
./run.sh grid_anim.py loop              # the moving grid -> out/grid/grid_loop.mp4
./run.sh grid_anim.py tour              # the tour        -> out/grid/tour.mp4
```

`mpc/` shows how the shuttle model's model predictive controller plans. The model drives a right turn at the intersection, and every plan it makes is kept (`mpc/record.py`). `mpc/make.py` shows each plan as a diagram with its speed and steering over the horizon, next to the 3D scene with the same plan on the road. `mpc/loop.py` shows the plan-and-apply cycle on a plain grid, slowed down where the turn starts.

`brake/` shows the shuttle's safety zones in a made-up emergency, simulated with the shuttle model: the shuttle speeds up, a car pulls out and crosses, and the outer area and the safety corridor light up as the shuttle slows and stops.

```sh
./run.sh mpc/make.py                    # -> mpc/out/mpc.mp4
./run.sh mpc/loop.py                    # -> mpc/out/mpc_loop.mp4
./run.sh brake/make.py                  # -> brake/out/brake.mp4
```

MPC and braking simulate the drive the first time and keep it in their `cache/` folder; delete that folder to simulate again.

`compare/` puts the shuttle model's drive of a recorded run next to the real shuttle's, in one scene: the model as the solid shuttle, the real one as a see-through ghost. If the model hits the other road user, a gray puddle shows where. Other runs are listed in `SCENARIOS` at the top of the file.

```sh
./run.sh compare/make.py                # -> compare/out/compare.mp4
```

### High-quality stills with Blender (optional)

The normal renderer is fast enough for video. For a single still with soft, ray-traced light and shadows, export the scene at one moment and render it in Blender's Cycles. `blender/get.sh` installs Blender as a Python package on its first run (several hundred MB).

```sh
./run.sh blender/export.py cut_in_087 30 out/cut_in_087_30.npz              # the scene at 30 s
./blender/get.sh blender/render.py out/cut_in_087_30.png out/cut_in_087_30.npz 96   # 96 samples
```

## Your own data

**Tracks.** One CSV file per road user, in map coordinates:

```
t,x,y,yaw,speed
0.00,858.50,1843.65,-1.5255,0.00
```

`t` is in s, `x` and `y` in m, `yaw` in rad (counterclockwise from east) and `speed` in m/s. `yaw` and `speed` are optional: without them they are worked out from the positions. Simulation output and recordings work the same way.

**Scene.** Add an entry to `scenes.py`:

```python
"mine": dict(users=[dict(path="tracks/ego.csv", kind="shuttle"),
                    dict(path="tracks/car.csv", kind="car", length=4.5, width=1.8)],
             start=10.0, end=25.0, view="behind"),
```

**Models.** `kind` is a key of `road_users.MODELS`: `shuttle`, `car`, `cyclist`, `pedestrian`, `box`. To add a new kind, write a function that returns a `Model`, with its parts given as (mesh, color) pairs facing +x, and add it to `MODELS`. `box` is the simplest model to start from.

**Map.** The road is built from the map in the shuttle model's format: GeoJSON lanes plus the OpenDRIVE file. For another map, change `scene.site` and `props.read_map`. Their output (shapes of road, walkway and grass, and sign positions) is all the rest of the pipeline uses.

**Trees.** The trees on the grass are the OBJ files in `assets/trees/`, picked at random. Put other OBJ files there to change them.

**Look.** All colors are in `colors.py`. View settings (camera angle, sun, trails, marker) are at the top of `view.py`.

## Data

The examples use the [JRC shuttle dataset](https://data.jrc.ec.europa.eu/dataset/670fbd31-27c9-461b-a500-101021360702), recorded by the European Commission's Joint Research Centre (JRC) at the ZalaZONE proving ground in Hungary, and the OpenDRIVE map of its Smart City module from [BME](https://auto.bme.hu/en/downloads/). Neither is part of this repository; download them as the [shuttle model's README](https://github.com/Laurensvanschreven/From-Proving-Ground-to-Simulation-A-Two-Dimensional-Behavior-Model-of-an-Automated-Shuttle) describes.

## Citation

See `CITATION.cff`, or use "Cite this repository" on GitHub.

## License

MIT, see `LICENSE`. The tree models in `assets/trees/` are included under the same license.
