"""Writes the example's tracks as CSV files (t, x, y, yaw, speed in map coordinates), the input any source can give:
the shuttle and the pickup of the JRC run cut_in_087, and a second car that drives the pickup's path 3 s later.
./run.sh example/make_tracks.py   then   ./run.sh animate.py example"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import scene  # noqa: F401  (puts the shuttle code on the path, for road_users.jrc)
import road_users

HERE = os.path.dirname(os.path.abspath(__file__))
LATER = 3.0                                     # the second car: the pickup's drive this much later [s]

shuttle, car = road_users.jrc("cut_in/cut_in_087")[:2]
os.makedirs(os.path.join(HERE, "tracks"), exist_ok=True)
road_users.write_csv(os.path.join(HERE, "tracks", "shuttle.csv"), shuttle.track)
road_users.write_csv(os.path.join(HERE, "tracks", "car.csv"), car.track)
later = road_users.Track(car.track.t + LATER, car.track.x, car.track.y, car.track.yaw, car.track.speed)
road_users.write_csv(os.path.join(HERE, "tracks", "car_later.csv"), later)
print("example/tracks: shuttle.csv, car.csv, car_later.csv")
