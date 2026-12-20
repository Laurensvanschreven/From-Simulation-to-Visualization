"""Simulates the braking example: a made-up emergency, driven by the shuttle model itself.

On a straight empty road the shuttle speeds up to its cruise speed. Shortly after, a car pulls out from the right and
crosses its path. The shuttle model's controller reacts as it would in the simulation: the car enters the outer area
(the shuttle slows down) and then the safety corridor (an emergency stop).

The state of every control step is saved to brake/cache/run.npz, so the video can be rendered without simulating
again; delete that file, or run this script, to simulate again. Positions are those of the shuttle's reference point
I (the point that moves without slipping sideways), as in the shuttle model. Running this script prints a summary of
the run, to check the timing.

Some names call the car "pedestrian" (pedestrian, PED, "ped"): the crossing road user started out as one."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
CACHE = os.path.join(HERE, "cache", "run.npz")

ROAD_M, CRUISE = 160.0, 19.41 / 3.6            # length of the road [m]; the shuttle's cruise speed [m/s], as in
                                               # the shuttle model's speed profile
V_START = 1.0                                  # starting speed [m/s]: the shuttle speeds up from here, and its
                                               # zones grow with its speed
FROM_Y, TO_Y = -9.5, 16.0                      # the car's center drives from y = FROM_Y (right) to TO_Y (left) [m]
CAR_ACCEL, CAR_TOP = 1.8, 3.6                  # the car's acceleration [m/s2] and top speed [m/s]
WALK_AFTER_CRUISE = 1.0                        # the car pulls out this long after the shuttle reaches cruise [s]
GAP_AT_WALK = 33.0                             # distance from the shuttle's point I to the car's path at that moment [m]
AFTER = 1.0                                    # the run goes on this long after the car has crossed [s]
PED = dict(length_m=5.33, width_m=1.85)        # the car's size: the pickup of the recorded cut-in tests [m]


def crossing_time():
    """How long the car takes to cross, from pulling out to reaching TO_Y [s]."""
    ramp = CAR_TOP / CAR_ACCEL
    return ramp + (TO_Y - FROM_Y - CAR_TOP * ramp / 2) / CAR_TOP


def pedestrian(t, cross_x, walk_at):
    """The car at time t: (x, y, speed) of its center. It drives along +y at x = cross_x, pulling out at walk_at [s]
    and speeding up to CAR_TOP."""
    u, ramp = max(t - walk_at, 0.0), CAR_TOP / CAR_ACCEL
    d = CAR_ACCEL * u * u / 2 if u < ramp else CAR_TOP * (u - ramp / 2)
    v = min(CAR_ACCEL * u, CAR_TOP)
    return cross_x, FROM_Y + d, v


def drive(cross_x=None, walk_at=None, duration=60.0):
    """Simulates the shuttle model driving the straight road for `duration` seconds; with the crossing car if cross_x
    is given. Returns one row per control step (time, position, heading, speed, acceleration command, whether the
    car is in the outer area or the safety corridor, emergency, slowdown asked by the outer area) and the model's
    parameters."""
    import scene  # noqa: F401  (puts the repository on the path)
    from common.scenario import Pose
    from shuttle_sim.config import SimConfig
    from shuttle_sim.control.controller import Controller
    from shuttle_sim.messages import AgentState, Command, Path
    from shuttle_sim.simulation import load_all
    from shuttle_sim.vehicle.bicycle import Vehicle
    cfg, params = SimConfig(), load_all()
    s = np.arange(0, ROAD_M, .1)
    path = Path(x=s.copy(), y=np.zeros_like(s), yaw=np.zeros_like(s), s=s, curvature=np.zeros_like(s))
    start = Pose(0.0, 0.0, 0.0)
    controller = Controller(path, cfg, params, v_start=V_START, start=start, start_command=Command(0., 0.))
    vehicle = Vehicle(start, params["vehicle"], speed=V_START)

    def agents(t):
        """The other road users the controller sees at time t."""
        if cross_x is None:
            return []
        x, y, v = pedestrian(t, cross_x, walk_at)
        return [AgentState("car", "vehicle", PED["length_m"], PED["width_m"], Pose(x, y, math.pi / 2), v)]

    # the vehicle moves every physics step; the controller decides at its own, slower rate
    dt, t, out = 1.0 / cfg.rates.physics_hz, 0.0, []
    while t < duration:
        state = vehicle.state
        controller.sense(t, agents(t))
        if controller.due(t):
            o = controller.step(state, agents(t))
            out.append((t, state.x, state.y, state.yaw, state.speed, o.command.accel, o.check.outer, o.check.corridor,
                        o.emergency, o.asks["slowdown (outer area)"]))
        vehicle.apply(o.command, dt)
        t += dt
    return np.array(out, dtype=float), params


def record():
    """Simulates the run and saves it to CACHE, with the size of both zones at every step, for drawing them."""
    free, _ = drive(duration=40.0)                 # first without the car, to find when the shuttle reaches cruise
    cruise_at = free[np.argmax(free[:, 4] > CRUISE - .02), 0]
    walk_at = float(cruise_at + WALK_AFTER_CRUISE)
    cross_x = float(np.interp(walk_at, free[:, 0], free[:, 1]) + GAP_AT_WALK)   # where the car's path crosses
    a, params = drive(cross_x, walk_at, walk_at + crossing_time() + AFTER)
    corridor, outer = params["safety_corridor"], params["outer_area"]
    v = a[:, 4]
    walk = np.array([pedestrian(x, cross_x, walk_at) for x in a[:, 0]])
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    # the zones' lengths ahead of the shuttle grow with speed, as in the model: a reach, plus a headway time times
    # the speed, plus (for the corridor) the stopping distance
    np.savez(CACHE, t=a[:, 0], x=a[:, 1], y=a[:, 2], yaw=a[:, 3], speed=v, accel=a[:, 5], in_outer=a[:, 6] > .5,
             in_corridor=a[:, 7] > .5, emergency=a[:, 8] > .5, slowdown=a[:, 9],
             corridor=corridor["reach_m"] + corridor["headway_s"] * v + v ** 2 / (2 * corridor["stopping_decel_mps2"]),
             outer=outer["reach_m"] + outer["headway_s"] * v, ped=walk,
             beside=(corridor["beside_m"], outer["beside_m"]), behind=outer["behind_m"], cross_x=cross_x,
             walk_at=walk_at)


def recorded():
    """The saved run as a dict of arrays; simulates it first if it is not saved yet."""
    if not os.path.exists(CACHE):
        record()
    return dict(np.load(CACHE))


if __name__ == "__main__":      # simulates again and prints when each zone is entered, when the shuttle stops,
                                # and how close it comes, to check the scenario
    if os.path.exists(CACHE):
        os.remove(CACHE)
    d = recorded()
    for k in ("in_outer", "in_corridor", "emergency"):
        on = np.flatnonzero(d[k])
        print(k, d["t"][on[0]].round(2) if len(on) else None)
    stop = np.flatnonzero(d["speed"] < .05)
    print("stops at", d["t"][stop[0]].round(2) if len(stop) else None, "bumper to the car's path",
          (d["cross_x"] - PED["width_m"] / 2 - d["x"][-1] - (.833 + 4.05 / 2)).round(2))
    gap = d["cross_x"] - PED["width_m"] / 2 - d["x"] - (.833 + 4.05 / 2)
    front = d["ped"][:, 1] + PED["length_m"] / 2
    print("closest: bumper to the car's side when the car's back is past -1.2:",
          gap[np.flatnonzero((d["ped"][:, 1] - PED["length_m"] / 2) < 1.2)[-1]].round(2))
    print("walks at", d["walk_at"], "crossing at x", d["cross_x"], "end", d["t"][-1])
    for t in np.arange(0, d["t"][-1], 1.):
        i = int(np.searchsorted(d["t"], t))
        print(t, "v", d["speed"][i].round(2), "a", d["accel"][i].round(2), "x", d["x"][i].round(1), "ped y",
              d["ped"][i, 1].round(2), d["in_outer"][i], d["in_corridor"][i], d["emergency"][i])
