"""Synchronized joint windows, with no dependency on a visual model.

v2 is read-only. Its ``t_s`` is a wall-clock proxy and reward presence is a
dataset assertion, not proof the recorder didn't substitute a zero. No implied
individual endings, simulated ticks or FPS-derived durations.

The opt-in dense v3 subset uses VidyaDataset's directory/manifest, but read it
with JointWindows, NOT legacy read_episode/finalize. Use write_joint_episode
with the same column names as the windows except:

* Store boundary clocks [T+1] as integer sim_time_ns, sim_tick or wall_time_ns
  as declared by ClockSpec, instead of dt. Other clocks may be preserved too.
* Supply already synchronized, reset-inclusive z separately in cache order.
  For v2 recorder caches the order is agent_ids. With no recorded view IDs,
  config.view_owners is an explicit assertion about the supplied cache.
  view_known means present AND fresh at this boundary. No async alignment,
  missing-field imputation, private projections, sparse events or slot reuse.
* Simulator records require allow_simulator_fields=True on both the writer
  and the window reader. This does not enable owner-private fields.
* Supply disc, cont (including zero-width axes), terminated, truncated. Masks
  default to all valid/present/known, eligible to present. Unflagged final
  transitions are censored unless end_known explicitly says otherwise. Omitting
  rewards/claims means no labels. Optional agent_ended and agent_end_known are
  [T,A] and do not reset the match. A claim target is 0 or a one-based agent.

This is single-writer local storage. Episode hashes cover numeric shards, not
external latent caches. Split IDs must be supplied by the recording adapter.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import Dataset

from .world_schema import ClockSpec, WorldSchema, validate_splits


def _column(data, key, shape, kind="bool", default=None):
    x = data.get(key, default)
    if x is None:
        raise ValueError(f"Missing {key}")
    x = np.asarray(x)
    if x.shape != shape:
        raise ValueError(f"Expected {key} shape {shape}, got {x.shape}")
    if kind == "bool":
        if x.dtype.kind != "b":
            raise ValueError(f"Expected boolean {key}")
        return x
    if kind == "int":
        if x.dtype.kind not in "iu" or (x.dtype.kind == "u" and np.any(x > np.iinfo(np.int64).max)):
            raise ValueError(f"Expected integer {key}")
        return x.astype(np.int64, copy=False)
    if x.dtype.kind not in "iuf":
        raise ValueError(f"Expected numeric {key}")
    return x


def _values(data, key, shape, known, default=None):
    x = _column(data, key, shape, "numeric", default)
    x = np.where(known, x, 0).astype(np.float32, copy=False)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite {key}")
    return x


def _elapsed(data, valid, clock: ClockSpec | None):
    shape = (len(valid) + 1,)
    if clock is None:
        # v2 tick may be an inferred step count. Never convert it to seconds.
        times = _column(data, "t_s", shape, "numeric")
        if data.get("tick") is not None:
            ticks = _column(data, "tick", shape, "int")
            if np.any((ticks[1:] < ticks[:-1]) & valid):
                raise ValueError("Backwards tick")
        dt = np.diff(times.astype(np.float64))
    else:
        key = {"simulation": "sim_time_ns", "ticks": "sim_tick", "wall": "wall_time_ns"}[clock.source]
        for name in ("sim_time_ns", "sim_tick", "wall_time_ns"):
            if name in data:
                times = _column(data, name, shape, "int")
                if np.any((times[1:] < times[:-1]) & valid):
                    raise ValueError(f"Backwards {name}")
        # Difference before conversion to float: timestamps can be epoch-ns.
        times = _column(data, key, shape, "int")
        scale = clock.tick_period_ns if key == "sim_tick" else 1
        dt = np.diff(times).astype(np.float64) * scale / 1e9
        if np.any(dt[valid] < clock.min_dt_s) or (
            clock.max_dt_s is not None and np.any(dt[valid] > clock.max_dt_s)
        ):
            raise ValueError("Clock interval outside schema range")
    dt = np.where(valid, dt, 0).astype(np.float32)
    if not np.isfinite(dt).all() or np.any(dt[valid] <= 0):
        raise ValueError("Expected finite positive dt on valid transitions")
    return dt


def _check_values(x, known, spec):
    values = x[known]
    if spec.bounds is not None:
        low, high = spec.bounds
        if np.any((values < low) | (values > high)):
            raise ValueError(f"{spec.name} outside declared bounds")
    if getattr(spec, "type", None) == "integer" and np.any(values != np.floor(values)):
        raise ValueError(f"Non-integer {spec.name}")
    if getattr(spec, "type", None) == "bool" and np.any((values != 0) & (values != 1)):
        raise ValueError(f"Non-boolean {spec.name}")


def _records(data, key, mask, width, schema, allow_simulator_fields):
    specs = []
    if schema is not None:
        scope = "agent" if key == "state" else "entity"
        specs = [f for f in schema.fields if f.scope == scope]
        allowed = {"public", "simulator"} if allow_simulator_fields else {"public"}
        if any(
            f.visibility not in allowed
            or f.input_source != "observation"
            or f.target_source != "observation"
            for f in specs
        ):
            raise ValueError(
                "Dense joint records require public observation fields or explicitly "
                "enabled simulator observations (allow_simulator_fields=True)"
            )
    x = _values(data, key, (*mask.shape, width), mask[..., None])
    offset = 0
    for field in specs:
        end = offset + int(np.prod(field.shape))
        _check_values(x[..., offset:end], mask, field)
        offset = end
    return x


def _label_mask(data, label, known, valid, width):
    shape = (len(valid), width)
    default = np.full(shape, label in data, bool)
    mask = _column(data, known, shape, default=default) & valid[:, None]
    if label not in data and mask.any():
        raise ValueError(f"Missing {label} labels")
    return mask


def _adapt(data, n, *, schema, agents, heads, continuous, views, state_dim, entity_dim, outcomes,
           allow_simulator_fields=False):
    """Validate and mask the selected columns. No padding or flattening of feature axes."""
    if n < 1:
        raise ValueError("Expected at least one transition")
    a, o = agents, n + 1
    valid = _column(data, "valid", (n,), default=np.ones(n, bool))
    terminated = _column(data, "terminated", (n,))
    truncated = _column(data, "truncated", (n,))
    done = _column(data, "done", (n,), default=terminated | truncated)
    known = ~(done & ~(terminated | truncated))
    known[-1] = terminated[-1] or truncated[-1]
    end_known = _column(data, "end_known", (n,), default=known) & valid
    present = _column(data, "present", (o, a), default=np.ones((o, a), bool))
    eligible = _column(data, "eligible", (n, a), default=present[:-1]) & valid[:, None]
    action_known = _column(data, "action_known", (n, a), default=eligible) & valid[:, None]
    if np.any(eligible & ~present[:-1]) or np.any(eligible & ~action_known):
        raise ValueError("Missing present agent or action for eligible slot")
    disc = _column(data, "disc", (n, a, len(heads)), "int")
    disc = np.where(eligible[..., None], disc, 0)
    if np.any((disc < 0) | (disc >= np.asarray(heads))):
        raise ValueError("Discrete action outside declared range")
    cont = _values(data, "cont", (n, a, continuous), eligible[..., None])
    if schema is not None:
        for i, action in enumerate(x for x in schema.actions if x.classes is None):
            _check_values(cont[..., i], eligible, action)
    out = dict(
        disc=disc,
        cont=cont,
        valid=valid,
        terminated=terminated,
        truncated=truncated,
        end_known=end_known,
        present=present,
        eligible=eligible,
        action_known=action_known,
        dt=_elapsed(data, valid, schema.clock if schema else None),
    )
    if schema is not None:
        ended = _column(data, "agent_ended", (n, a), default=np.zeros((n, a), bool))
        out["agent_end_known"] = _label_mask(data, "agent_ended", "agent_end_known", valid, a)
        out["agent_ended"] = ended & out["agent_end_known"]
        if np.any(~present[:-1] & present[1:] & valid[:, None]):
            raise ValueError("Agent births/slot reuse are unsupported")
    if state_dim:
        out["state"] = _records(data, "state", present, state_dim, schema, allow_simulator_fields)
    if views:
        out["view_known"] = _column(data, "view_known", (o, views), default=np.ones((o, views), bool))
    if outcomes:
        mask = _label_mask(data, "reward", "reward_known", valid, a)
        out["reward_known"] = mask
        out["reward"] = _values(data, "reward", (n, a), mask, np.zeros((n, a), np.float32))
    if entity_dim:
        if schema is None:
            raise ValueError("v2 does not identify entities")
        e = len(schema.entity_ids)
        exists = _column(data, "entity_exists", (o, e), default=np.ones((o, e), bool))
        if np.any(~exists[:-1] & exists[1:] & valid[:, None]):
            raise ValueError("Entity births/slot reuse are unsupported")
        out["entity_exists"] = exists
        out["entities"] = _records(data, "entities", exists, entity_dim, schema, allow_simulator_fields)
        if schema.claim:
            mask = _label_mask(data, "claim_target", "claim_known", valid, e)
            target = _column(data, "claim_target", (n, e), "int", np.zeros((n, e), np.int64))
            target = np.where(mask, target, 0)
            if np.any((target < 0) | (target > a)):
                raise ValueError("Invalid claim_target")
            tick, item = np.nonzero(target)
            winner = target[tick, item] - 1
            if not (exists[tick, item] & eligible[tick, winner]).all():
                raise ValueError("Claim requires an existing item and eligible winner")
            out.update(claim_target=target, claim_known=mask)
    return out, done | terminated | truncated


def _v2(ep, cfg):
    n = ep.n_transitions
    if ep.schema_version != 2 or ep.n_obs != n + 1:
        raise ValueError("Expected v2 with T+1 observations")
    if list(ep.agent_ids) != list(cfg.agent_ids):
        raise ValueError("Recorded agent_ids do not match fixed roster")
    data = dict(
        disc=ep.disc_action,
        cont=ep.cont_action,
        terminated=ep.terminated,
        truncated=ep.truncated,
        done=ep.done,
        valid=ep.valid,
        t_s=ep.t_s,
        tick=getattr(ep, "tick", None),
    )
    if cfg.state_dim:
        if not ep.has_state:
            raise ValueError("Missing observation state")
        data["state"] = ep.state
    if cfg.predict_outcomes and ep.has_reward:
        data["reward"] = ep.reward
    return data, n


def _check_config(info, cfg, schema):
    agents = list(cfg.agent_ids)
    owners = list(cfg.view_owners)
    if not agents or len(set(agents)) != len(agents):
        raise ValueError("Expected a nonempty unique roster")
    if min(cfg.state_dim, cfg.entity_dim, cfg.cont_dim) < 0 or any(h < 1 for h in cfg.disc_heads):
        raise ValueError("Invalid dimensions or action heads")
    if len(cfg.disc_names) != len(cfg.disc_heads) or len(cfg.cont_names) != cfg.cont_dim:
        raise ValueError("Expected one name per action coordinate")
    names = [*cfg.disc_names, *cfg.cont_names]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate action name")
    if not (cfg.state_dim or cfg.entity_dim or owners):
        raise ValueError("Expected state, entities or views")
    for key in ("agent_ids", "disc_heads", "disc_names", "cont_names", "cont_dim"):
        expected = getattr(cfg, key)
        if key != "cont_dim":
            expected = list(expected)
        if key in info and info[key] != expected:
            raise ValueError(f"Dataset {key} does not match config")
    if schema is not None:
        for dim, scope in ((cfg.state_dim, "agent"), (cfg.entity_dim, "entity")):
            if dim and dim != schema.width(scope):
                raise ValueError(f"Wrong {scope} feature width")
    if not owners:
        return
    if any(type(i) is not int or not 0 <= i < len(agents) for i in owners):
        raise ValueError("Invalid view_owners")
    if len(cfg.frame_hw) != 2 or any(x <= 0 or x % 32 for x in cfg.frame_hw):
        raise ValueError("Expected frame_hw divisible by 32")
    # v2 ImageCodec caches are stacked by agent_ids, never video_files insertion order.
    expected = info.get("view_owners")
    ids = info.get("view_ids")
    if ids is not None:
        if len(ids) != len(owners) or len(set(ids)) != len(ids):
            raise ValueError("Expected one owner per unique view")
        if expected is None and all(view in agents for view in ids):
            expected = [agents.index(view) for view in ids]
    if expected is not None and owners != expected:
        raise ValueError("Configured view_owners disagree with cache order")


def _file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _read_v3(root, meta, schema, cfg):
    path = root / meta["data_file"]
    if meta["schema_digest"] != schema.digest or _file_digest(path) != meta["sha256"]:
        raise ValueError("Schema or shard checksum mismatch")
    skip = set()
    if not cfg.state_dim:
        skip.add("state")
    if not cfg.entity_dim:
        skip.update(("entities", "entity_exists", "claim_target", "claim_known"))
    if not cfg.view_owners:
        skip.add("view_known")
    if not cfg.predict_outcomes:
        skip.update(("reward", "reward_known"))
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files if k not in skip}, meta["length"]


def _runs(valid, reset, length):
    """Every full window once; pad only otherwise-lost short ending runs."""
    run = 0
    for i, ok in enumerate(valid):
        run = run + 1 if ok else 0
        if run >= length:
            yield i + 1 - length, length
        elif reset[i] and run:
            yield i + 1 - run, run
        if reset[i]:
            run = 0


class JointWindows(Dataset):
    """Index one synchronized match per row. Tensors are read-only views by contract.

    Short ending runs have zero right padding (dt repeats its last legal value);
    all padded masks, including valid, are false. No window spans a gap/reset.
    """

    def __init__(self, dataset, cache: Path | None, config, *, split: str, length: int,
                 allow_simulator_fields: bool = False):
        if length < 1:
            raise ValueError("Window length must be positive")
        if config.view_owners and cache is None:
            raise ValueError("Visual windows require a reset-inclusive cache")
        self.length = length
        self.rows = []
        self.episodes = {}
        self.terminals = 0
        self._sizes = []
        info = getattr(dataset, "info", {})
        if info.get("schema_version", 2) not in (2, 3):
            raise ValueError("Joint windows require v2 or dense v3")
        schema = None
        rows = dataset.episodes
        if getattr(dataset, "split", None) is not None:
            rows = _manifest(dataset.root / "meta" / "episodes.jsonl")
        self.split_digest = validate_splits(rows)
        if info.get("schema_version") == 3:
            schema = WorldSchema.model_validate_json((dataset.root / "meta/schema.json").read_bytes())
            if info != schema.dataset_info():
                raise ValueError("Inconsistent v3 schema and dataset info")
        self.schema = schema
        self.clock_source = schema.clock.source if schema else "wall"
        _check_config(info, config, schema)
        for index, meta in enumerate(dataset.episodes):
            if meta.get("split", "train") != split:
                continue
            ep_id = int(meta["episode_idx"])
            try:
                if schema is None:
                    if meta.get("schema_version", 2) != 2:
                        raise ValueError("Expected v2 episode")
                    if config.view_owners and meta.get("video_files"):
                        if set(meta["video_files"]) != set(config.agent_ids) or list(
                            config.view_owners
                        ) != list(range(len(config.agent_ids))):
                            raise ValueError("Expected one v2 recorded view per agent in roster order")
                    ep = dataset.read_episode(index)
                    if ep.episode_idx != ep_id:
                        raise ValueError("Mismatched episode ID")
                    data, n = _v2(ep, config)
                else:
                    if meta["schema_version"] != 3 or meta["agent_ids"] != list(schema.agent_ids):
                        raise ValueError("Mismatched v3 episode schema")
                    data, n = _read_v3(dataset.root, meta, schema, config)
                if meta.get("length", n) != n or meta.get("n_obs", n + 1) != n + 1:
                    raise ValueError("Expected T+1 observations per manifest")
                arrays, reset = _adapt(
                    data,
                    n,
                    schema=schema,
                    agents=len(config.agent_ids),
                    heads=config.disc_heads,
                    continuous=config.cont_dim,
                    views=len(config.view_owners),
                    state_dim=config.state_dim,
                    entity_dim=config.entity_dim,
                    outcomes=config.predict_outcomes,
                    allow_simulator_fields=allow_simulator_fields,
                )
                if config.view_owners:
                    assert cache is not None
                    z = np.load(cache / f"ep_{ep_id:06d}.npy", mmap_mode="c", allow_pickle=False)
                    h, w = config.frame_hw
                    shape = (n + 1, len(config.view_owners), (h // 32) * (w // 32), 64)
                    if z.shape != shape or z.dtype not in (np.float16, np.float32):
                        raise ValueError(
                            f"Expected reset-inclusive float cache {shape}, got {z.shape} {z.dtype}"
                        )
                    arrays["z"] = z
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Episode {ep_id}: {exc}") from exc
            self.episodes[ep_id] = {k: torch.from_numpy(v) for k, v in arrays.items()}
            for start, size in _runs(arrays["valid"], reset, length):
                self.rows.append((ep_id, start))
                self._sizes.append(size)
                last = start + size - 1
                self.terminals += int(arrays["terminated"][last] and arrays["end_known"][last])
        if not self.rows:
            raise ValueError(f"No usable {split} windows of length {length}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        episode, start = self.rows[index]
        size = self._sizes[index]
        row = {}
        for name, value in self.episodes[episode].items():
            obs = name in ("state", "present", "entities", "entity_exists", "z", "view_known")
            x = value[start : start + size + int(obs)]
            if size < self.length:
                pad = x.new_zeros((self.length - size, *x.shape[1:]))
                if name == "dt":
                    pad.fill_(x[-1])
                x = torch.cat((x, pad))
            row[name] = x
        if "z" in row and not row["view_known"].all():
            row["z"] = row["z"].masked_fill(~row["view_known"][..., None, None], 0)
        return row


def _manifest(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _publish(path, text):
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        f.write(text)
    Path(f.name).replace(path)


def write_joint_episode(
    root: Path,
    schema: WorldSchema,
    arrays: dict[str, np.ndarray],
    *,
    episode_idx: int,
    split: str,
    match_id: str,
    start_family: str,
    branch_family: str | None = None,
    allow_simulator_fields: bool = False,
) -> dict:
    """Validate one dense v3 match and atomically publish its manifest entry last."""
    if not split or not match_id or not start_family:
        raise ValueError("Expected split, match_id and start_family")
    info = schema.dataset_info()
    allowed = {
        "sim_time_ns",
        "sim_tick",
        "wall_time_ns",
        "valid",
        "terminated",
        "truncated",
        "disc",
        "cont",
        "reward",
        "reward_known",
        "end_known",
        "present",
        "eligible",
        "action_known",
        "agent_ended",
        "agent_end_known",
    }
    if info["agent_state_dim"]:
        allowed.add("state")
    if schema.views:
        allowed.add("view_known")
    if schema.entity_ids:
        allowed.update(("entities", "entity_exists"))
    if schema.claim:
        allowed.update(("claim_target", "claim_known"))
    if extra := arrays.keys() - allowed:
        raise ValueError(f"Undeclared columns: {sorted(extra)}")
    if "disc" not in arrays or np.ndim(arrays["disc"]) != 3:
        raise ValueError("Expected disc[T,A,K]")
    n = len(arrays["disc"])
    _adapt(
        arrays,
        n,
        schema=schema,
        agents=len(schema.agent_ids),
        heads=info["disc_heads"],
        continuous=info["cont_dim"],
        views=len(schema.views),
        state_dim=info["agent_state_dim"],
        entity_dim=info["entity_dim"],
        outcomes=True,
        allow_simulator_fields=allow_simulator_fields,
    )
    root = Path(root)
    meta = root / "meta"
    manifest = meta / "episodes.jsonl"
    schema_file = meta / "schema.json"
    shard = root / f"data/ep_{episode_idx:06d}.npz"
    if schema_file.exists():
        if WorldSchema.model_validate_json(schema_file.read_bytes()) != schema:
            raise ValueError("Cannot mix recording schemas")
        if json.loads((meta / "info.json").read_text()) != info:
            raise ValueError("Inconsistent v3 schema and dataset info")
    elif manifest.exists() or (meta / "info.json").exists():
        raise ValueError("Cannot append v3 to a legacy dataset")
    rows = _manifest(manifest) if manifest.exists() else []
    row = dict(
        schema_version=3,
        schema_digest=schema.digest,
        episode_idx=episode_idx,
        split=split,
        match_id=match_id,
        start_family=start_family,
        branch_family=branch_family,
        agent_ids=list(schema.agent_ids),
        length=n,
        n_obs=n + 1,
        data_file=str(shard.relative_to(root)),
        has_reward="reward" in arrays,
    )
    rows.append(row)
    validate_splits(rows)
    if shard.exists():
        raise FileExistsError(shard)
    meta.mkdir(exist_ok=True, parents=True)
    shard.parent.mkdir(exist_ok=True, parents=True)
    if not schema_file.exists():
        _publish(schema_file, schema.model_dump_json(indent=2))
        _publish(meta / "info.json", json.dumps(info, indent=2))
    with NamedTemporaryFile(dir=shard.parent, delete=False) as f:
        np.savez_compressed(f, **arrays)
    temp = Path(f.name)
    row["sha256"] = _file_digest(temp)
    temp.replace(shard)
    _publish(manifest, "".join(json.dumps(item) + "\n" for item in rows))
    return row
