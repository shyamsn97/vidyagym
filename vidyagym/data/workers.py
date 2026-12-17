"""Independent, resumable local game slots. Hosts and isolation are caller-managed."""

import hashlib
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .dataset import VidyaDataset
from .policies import policy_revision
from .writer import atomic_json, source_hash


def _run_slot(env_id, shard, settings):
    from .collect import collect

    previous = VidyaDataset(shard)
    if len(previous):
        previous.validate(video=False).raise_for_errors()
        if previous.info.get("episodes") != len(previous):
            previous.finalize()
        settings["seed"] += len(previous)
        if settings["episodes"] is not None:
            settings["episodes"] -= len(previous)
            if settings["episodes"] <= 0:
                return
        elif settings["decisions"] is not None:
            settings["decisions"] -= sum(
                math.ceil(r["length"] / settings["action_repeat"]) for r in previous.episodes
            )
            if settings["decisions"] <= 0:
                return
        else:
            seconds = sum(ep.t_s[-1] - ep.t_s[0] for ep in previous.iter_episodes())
            settings["hours"] -= seconds / 3600
            if settings["hours"] <= 1e-12:
                return
    collect(env_id, shard, **settings)


def collect_shards(env_id, out, workers, slots, resume, **settings):
    """Partition a quota before starting games; only the parent commits the final snapshot."""
    policy = settings["policy"]
    if not isinstance(env_id, (str, Path)) or not isinstance(policy, (str, Path)):
        raise ValueError("Sharded jobs require an environment ID and importable policy spec")
    if slots is None:
        slots = [{}]
    if len(slots) != workers or len({json.dumps(s, sort_keys=True) for s in slots}) != workers:
        raise ValueError("Supply distinct, isolated worker_options for every game slot")
    target = next(k for k in ("episodes", "decisions", "hours") if settings[k] is not None)
    total = settings[target]
    if target != "hours" and total < workers:
        raise ValueError("Fewer assignments than workers")
    describe = settings["describe"]
    key = dict(
        settings,
        env_id=str(env_id),
        policy=str(policy),
        slots=slots,
        describe=(getattr(describe, "__qualname__", None), source_hash(describe)),
        revision=policy_revision(policy),
    )
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    work = out.with_name(f".{out.name}.shards")
    plan = work / "plan.json"
    if plan.exists():
        if not resume or json.loads(plan.read_text())["digest"] != digest:
            raise ValueError("Existing collection plan differs or resume was not requested")
        if out.exists():
            ds = VidyaDataset(out)
            ds.validate(video=False).raise_for_errors()
            return ds
    else:
        if out.exists() or work.exists():
            raise FileExistsError("Use a new directory for a sharded run")
        atomic_json(plan, {"digest": digest})

    shards, jobs = [], []
    for i, options in enumerate(slots):
        shard = work / str(i)
        shards.append(shard)
        # Reserve independent seed ranges; the total never depends on completion order.
        budget = total / workers if target == "hours" else total // workers + int(i < total % workers)
        offset = i * 1_000_000 if target == "hours" else i * (total // workers) + min(i, total % workers)
        args = dict(
            settings,
            seed=settings["seed"] + offset,
            env_options={**(settings["env_options"] or {}), **options},
        )
        args[target] = budget
        jobs.append((env_id, shard, args))
    if workers == 1:
        _run_slot(*jobs[0])
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_run_slot, *job) for job in jobs]
            for future in futures:
                future.result()
    batches = [VidyaDataset(path) for path in shards]
    revisions = {row.get("policy_revision") for ds in batches for row in ds.episodes}
    if len(revisions) != 1:
        raise ValueError("Policy revision changed across shards; start a new batch")
    return VidyaDataset.merge(batches, out)
