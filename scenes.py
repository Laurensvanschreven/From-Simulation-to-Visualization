"""The scenes that can be rendered, by name: ./run.sh animate.py <name>

Each scene is a dict with these keys:

  Who is in it (one of the two):
    run     a JRC recording, loaded through the shuttle model's code (road_users.jrc)
    users   a list of road users from CSV files, each dict(path=..., kind=..., length=..., width=..., model=...);
            see road_users.read_csv. kind is a key of road_users.MODELS; model optionally an OBJ file to show instead.
  The first road user is the subject: a following camera stays on it and the yellow marker floats above it.

  When:
    start, end   the part of the tracks shown, in seconds

  How it is seen:
    view    "behind" or "ahead": the camera follows the subject from that side, and a block of road around it moves
            along; "fixed": the camera stands still and shows one block of the map
    reach   for a following view: how much road is shown around the subject, in meters (left, right, ahead, behind)
    block   for the fixed view: the part of the map shown, (x0, x1, y0, y1) in map meters
    camera  for the fixed view: the compass direction the camera looks from, in degrees counterclockwise from east
    north   True when the subject drives north: the following camera and the sun turn half way around with it
"""
SCENES = {
    # four runs of the JRC dataset
    "cut_in": dict(run="cut_in_30_kph/cut_in_091", start=13.8, end=25.6, north=True, view="behind",
                   reach=(8.5, 19.5, 24., 14.)),
    "intersection": dict(run="intersection_yield_right/yield_wo_any_object_right_053", start=18.4, end=29.6,
                         view="fixed", block=(740., 791., 1653., 1686.), camera=-50),
    "pedestrian": dict(run="pedestrian_crossing/child_crossing_50_030", start=13.0, end=22.2, north=True, view="ahead",
                       reach=(6.5, 13.5, 17., 9.)),
    "cut_in_087": dict(run="cut_in/cut_in_087", start=15.0, end=39.6, view="behind",
                       block=(842.5, 864.5, 1699.0, 1772.0), camera=45),
    # the general way in: road users from CSV files, here three of them (example/make_tracks.py writes the files)
    "example": dict(users=[dict(path="example/tracks/shuttle.csv", kind="shuttle"),
                           dict(path="example/tracks/car.csv", kind="car", length=5.33, width=1.85),
                           dict(path="example/tracks/car_later.csv", kind="car", length=5.33, width=1.85)],
                    start=15.0, end=39.6, view="fixed", block=(842.5, 864.5, 1699.0, 1772.0), camera=45),
}
