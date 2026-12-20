"""Writes the tracks of the "example" scene as CSV files, the input format for your own data (see the README):
one file per road user with the columns t, x, y, yaw, speed, in map coordinates.

The tracks are the shuttle and the pickup of the JRC run cut_in_087, plus a second pickup that drives exactly the same
path 3 seconds later, to show a scene with more than two road users.

    ./run.sh example/make_tracks.py     then     ./run.sh animate.py example"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import scene  # noqa: F401  (makes the shuttle model's code importable, which road_users.jrc needs)
import road_users

HERE = os.path.dirname(os.path.abspath(__file__))
LATER = 3.0                                     # how much later the second pickup follows the first [s]

shuttle, car = road_users.jrc("cut_in/cut_in_087")[:2]
os.makedirs(os.path.join(HERE, "tracks"), exist_ok=True)
road_users.write_csv(os.path.join(HERE, "tracks", "shuttle.csv"), shuttle.track)
road_users.write_csv(os.path.join(HERE, "tracks", "car.csv"), car.track)
later = road_users.Track(car.track.t + LATER, car.track.x, car.track.y, car.track.yaw, car.track.speed)
road_users.write_csv(os.path.join(HERE, "tracks", "car_later.csv"), later)
print("example/tracks: shuttle.csv, car.csv, car_later.csv")
