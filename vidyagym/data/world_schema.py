"""Torch-free metadata for the synchronized, fixed-slot joint recording format.

Tuple order is wire order. A slot's string ID is constant for an episode (generation
zero); there is one homogeneous role/codec. Fields describe contiguous segments
of the last axis, not keys to sort. Never derive semantics from a Gym shape.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

Name = Annotated[str, Field(min_length=1)]


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class FieldSpec(_Spec):
    name: Name
    scope: Literal["agent", "entity"]
    type: Literal["float", "integer", "bool", "vector"]
    units: Name
    shape: tuple[PositiveInt, ...] = ()
    visibility: Literal["public", "owner", "simulator"]
    input_source: Literal["observation", "none"] = "observation"
    target_source: Literal["observation", "none"] = "observation"
    normalization: Literal["none"] = "none"
    bounds: tuple[float, float] | None = None
    missingness: Literal["absent_slot"] = "absent_slot"

    @model_validator(mode="after")
    def check_bounds(self) -> Self:
        if self.bounds and self.bounds[0] > self.bounds[1]:
            raise ValueError(f"Inverted bounds on {self.name}")
        return self


class ActionSpec(_Spec):
    """One encoded coordinate; discrete codes are zero-based."""

    name: Name
    semantics: Literal["hold", "edge", "categorical", "relative", "absolute", "axis"]
    units: Name
    classes: PositiveInt | None = None
    values: tuple[Name, ...] = ()
    bounds: tuple[float, float] | None = None

    @model_validator(mode="after")
    def check_encoding(self) -> Self:
        if self.semantics in ("hold", "edge", "categorical"):
            if self.classes is None or self.bounds is not None:
                raise ValueError(f"Expected discrete classes for {self.name}")
            if self.values and (
                len(set(self.values)) != self.classes or len(self.values) != self.classes
            ):
                raise ValueError(f"Expected one distinct label per class for {self.name}")
        elif self.classes is not None or self.values:
            raise ValueError(f"Expected continuous coordinate for {self.name}")
        if self.bounds and self.bounds[0] > self.bounds[1]:
            raise ValueError(f"Inverted bounds on {self.name}")
        return self


class ViewSpec(_Spec):
    id: Name
    owner: Name


class ClockSpec(_Spec):
    """Wall time is explicitly a proxy, never evidence of simulation rate."""

    source: Literal["simulation", "ticks", "wall"]
    tick_period_ns: PositiveInt | None = None
    min_dt_s: float = Field(default=0, ge=0)
    max_dt_s: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def check_clock(self) -> Self:
        if self.source == "ticks" and self.tick_period_ns is None:
            raise ValueError("Verified ticks require tick_period_ns")
        if self.max_dt_s is not None and self.max_dt_s < self.min_dt_s:
            raise ValueError("Inverted clock range")
        return self


class WorldSchema(_Spec):
    schema_version: Literal[3] = 3
    id: Name
    rules_id: Name
    agent_ids: tuple[Name, ...]
    role: Name
    codec_id: Name
    actions: tuple[ActionSpec, ...]
    action_source: Literal["requested", "applied", "unknown"]
    clock: ClockSpec
    fields: tuple[FieldSpec, ...] = ()
    entity_ids: tuple[Name, ...] = ()
    views: tuple[ViewSpec, ...] = ()
    claim: bool = False

    @model_validator(mode="after")
    def check_schema(self) -> Self:
        if not self.agent_ids or not self.actions:
            raise ValueError("Expected agents and controls")
        for kind, ids in (
            ("agent", self.agent_ids),
            ("entity", self.entity_ids),
            ("view", [v.id for v in self.views]),
            ("action", [a.name for a in self.actions]),
            ("field", [(f.scope, f.name) for f in self.fields]),
        ):
            if len(set(ids)) != len(ids):
                raise ValueError(f"Duplicate {kind} ID")
        if any(v.owner not in self.agent_ids for v in self.views):
            raise ValueError("Unknown view owner")
        if bool(self.entity_ids) != bool(self.width("entity")) or (self.claim and not self.entity_ids):
            raise ValueError("Entity slots and fields must agree; claims require entities")
        if not self.fields and not self.views:
            raise ValueError("Expected an observation modality")
        return self

    def width(self, scope: str) -> int:
        return sum(math.prod(f.shape) for f in self.fields if f.scope == scope)

    @property
    def view_owners(self) -> list[int]:
        return [self.agent_ids.index(v.owner) for v in self.views]

    @property
    def digest(self) -> str:
        return _digest(self.model_dump(mode="json"))

    def dataset_info(self) -> dict:
        """VidyaDataset-compatible metadata; its legacy state_dim is flattened."""
        continuous = [a.name for a in self.actions if a.classes is None]
        return dict(
            schema_version=3,
            schema_digest=self.digest,
            env_id=self.id,
            agent_ids=list(self.agent_ids),
            view_ids=[v.id for v in self.views],
            view_owners=self.view_owners,
            has_state=bool(self.width("agent")),
            state_dim=self.width("agent") * len(self.agent_ids),
            agent_state_dim=self.width("agent"),
            entity_dim=self.width("entity"),
            disc_names=[a.name for a in self.actions if a.classes is not None],
            disc_heads=[a.classes for a in self.actions if a.classes is not None],
            cont_names=continuous,
            cont_dim=len(continuous),
        )


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_splits(episodes: Iterable[dict]) -> str:
    """Reject cross-split edges (and thus paths) and hash the supplied assignments.

    IDs are dataset-wide. Recorders supply canonical families incorporating build,
    map and start provenance; plain v2 seeds need not identify matching starts.
    """
    seen = {}
    rows = {}
    for row in episodes:
        index = int(row["episode_idx"])
        if index < 0 or index in rows:
            raise ValueError(f"Invalid or duplicate episode ID {index}")
        split = row.get("split", "train")
        if row.get("schema_version") == 3:
            if not row.get("split") or row.get("match_id") is None or row.get("start_family") is None:
                raise ValueError(f"Missing v3 split provenance in episode {index}")
        groups = {}
        for key in ("match_id", "start_family", "branch_family"):
            value = row.get(key)
            if value is None:
                continue
            if not isinstance(value, (str, int)) or value == "":
                raise ValueError(f"Invalid {key} in episode {index}")
            if seen.setdefault((key, str(value)), split) != split:
                raise ValueError(f"{key} {value!r} crosses splits in episode {index}")
            groups[key] = value
        rows[index] = (split, groups)
    return _digest(rows)
