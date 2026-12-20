"""The scenes to show: ./run.sh animate.py <name>
the road users, the first one the subject (the camera follows it, the marker stands above it), either
  run: a JRC recording (road_users.jrc), or
  users: CSV files, each dict(path=..., kind=..., length=..., width=...) (road_users.read_csv); kind: a key of
  road_users.MODELS
start, end: the part shown [s]
north: the subject drives north instead of south, so the block, camera and sun turn half way around
view: "behind" or "ahead" follow the subject; "fixed": a still map, with its
  block (x0, x1, y0, y1) [map m], camera (compass side from east [deg])
block around a moving subject: reach = meters left, right, ahead and behind it"""
SCENES = {
    "cut_in": dict(run="cut_in_30_kph/cut_in_091", start=13.8, end=25.6, north=True, view="behind",
                   reach=(8.5, 19.5, 24., 14.)),
    "intersection": dict(run="intersection_yield_right/yield_wo_any_object_right_053", start=18.4, end=29.6,
                         view="fixed", block=(740., 791., 1653., 1686.), camera=-50),
    "pedestrian": dict(run="pedestrian_crossing/child_crossing_50_030", start=13.0, end=22.2, north=True, view="ahead",
                       reach=(6.5, 13.5, 17., 9.)),
    "cut_in_087": dict(run="cut_in/cut_in_087", start=15.0, end=39.6, view="behind",
                       block=(842.5, 864.5, 1699.0, 1772.0), camera=45),
    # the general way in: tracks from CSV files (example/make_tracks.py writes them), here three road users
    "example": dict(users=[dict(path="example/tracks/shuttle.csv", kind="shuttle"),
                           dict(path="example/tracks/car.csv", kind="car", length=5.33, width=1.85),
                           dict(path="example/tracks/car_later.csv", kind="car", length=5.33, width=1.85)],
                    start=15.0, end=39.6, view="fixed", block=(842.5, 864.5, 1699.0, 1772.0), camera=45),
}
