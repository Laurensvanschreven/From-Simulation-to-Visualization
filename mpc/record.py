"""Simulates the MPC examples: the shuttle model drives one recorded run (RUN, a right turn at the intersection),
and every plan its model predictive controller (MPC) makes is kept.

Each plan is what the MPC predicts for the next N steps: the shuttle's states (position, heading, speed) and the
inputs (acceleration, steering) it would apply, and the speed reference it follows. To catch the plans, the MPC's
solve method is wrapped for the run, so the shuttle model itself needs no change.

Saved to mpc/cache/plans.npz, so the videos can be rendered without simulating again; delete that file to simulate
again. Running this script prints a short summary of the plans."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
CACHE = os.path.join(HERE, "cache", "plans.npz")
RUN = "intersection_yield_right/yield_wo_any_object_right_053"      # the JRC run to drive: a right turn


def record():
    """Simulates RUN and saves every plan with the shuttle's state at that moment, and the path it follows."""
    import scene  # noqa: F401  (puts the repository on the path)
    import shuttle_sim.control.mpc as mpc
    from shuttle_sim.config import SimConfig
    from shuttle_sim.simulation import simulate
    kept, solve = [], mpc.Mpc.solve

    def keep(self, state, progress_index, speed_limit):     # the MPC's solve, keeping a copy of each plan
        out = solve(self, state, progress_index, speed_limit)
        kept.append((state.t, (state.x, state.y, state.yaw, state.speed, state.steer), out.planned_states,
                     out.planned_inputs, out.speed_reference, out.solved))
        return out

    mpc.Mpc.solve = keep
    run = simulate(RUN, SimConfig())
    p = run.path
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, t=np.array([k[0] for k in kept]), state=np.array([k[1] for k in kept]),
             plan=np.array([k[2] for k in kept]), inputs=np.array([k[3] for k in kept]),
             vref=np.array([k[4] for k in kept]), solved=np.array([k[5] for k in kept]),
             path=np.column_stack([p.x, p.y, p.yaw, p.s, p.curvature]))


def plans():
    """The saved plans as a dict of arrays; simulates first if they are not saved yet."""
    if not os.path.exists(CACHE):
        record()
    return dict(np.load(CACHE))


if __name__ == "__main__":      # prints how many plans there are and a few of them, to check the run
    d = plans()
    print(len(d["t"]), "plans,", d["t"][0], "to", d["t"][-1], "s; solved", d["solved"].mean())
    for t in (12, 16, 20, 22, 24, 26):
        i = int(np.searchsorted(d["t"], t))
        print(t, "state", d["state"][i].round(2), "plan end", d["plan"][i][-1].round(1), "delta0",
              np.degrees(d["inputs"][i][0, 1]).round(1), "vref", d["vref"][i][[0, 10, 25, 49]].round(2))
