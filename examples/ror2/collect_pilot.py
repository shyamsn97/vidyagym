"""Two bounded, same-seed development runs. Requires the installed RoR2 game package."""

import argparse
import faulthandler
import json
from pathlib import Path

import numpy as np

import vidyagym as vg
from vidyagym.gym.policies.loader import load_teacher


class Detour:
    """Keep the teacher's camera and navigation, briefly deviate, then let it recover."""

    def __init__(self, env):
        self.env = env
        self.teacher = load_teacher("auto", "ror2/stage", env)

    def reset(self):
        self.teacher.reset()
        self.t = 0

    def act(self, obs, info):
        action = self.teacher(obs, info, self.env)
        state = obs["agent_0"]["state"]
        if 16 <= self.t < 28 and state["grounded"] and state["phase"] == 0:
            action["agent_0"].update(w=0, a=1, d=0, s=0, ctrl=0)
        self.t += 1
        return action


def describe(step):
    state = step.obs["agent_0"]["state"]
    velocity = np.asarray(state["velocity"])
    facing = np.asarray(state["look"])
    lateral = np.dot(velocity, np.cross([0, 1, 0], facing))
    return {
        "lateral_speed": float(abs(lateral)),
        "phase": int(state["phase"]),
        "range": float(step.info.get("reset", step.info)["privileged"]["range"]),
        "grounded": bool(state["grounded"]),
        "left": bool(step.action["agent_0"]["a"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3100)
    parser.add_argument("--steps", type=int, default=96)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    batches, report = [], {}
    print("Opening ror2/stage at 8 Hz", flush=True)
    with vg.make("ror2/stage", fps=8, frame="640x360", record=False) as env:
        for name, policy in [("baseline", "teacher"), ("detour", Detour(env))]:
            print(f"Starting {name}: seed={args.seed}, cap={args.steps}", flush=True)
            ds = vg.collect(
                env,
                args.out / name,
                policy=policy,
                describe=describe,
                seed=args.seed,
                split="train",
                episodes=1,
                max_steps=args.steps,
                fps=8,
                action_repeat=1,
            )
            ds.validate().raise_for_errors()
            rows = ds.descriptors(0)
            report[name] = dict(
                decisions=len(rows),
                lateral_steps=sum(r["lateral_speed"] > 3 for r in rows),
                left_requests=sum(r["left"] for r in rows),
                range_start=rows[0]["range"],
                range_last=rows[-1]["range"],
                measured_fps=ds.info["measured_fps"],
            )
            print(name, report[name], flush=True)
            batches.append(ds)
    vg.Dataset.merge(batches, out=args.out / "dataset")
    (args.out / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    # Leave useful startup evidence even when an external host deadline kills the process.
    faulthandler.dump_traceback_later(120, repeat=True)
    try:
        main()
    finally:
        faulthandler.cancel_dump_traceback_later()
