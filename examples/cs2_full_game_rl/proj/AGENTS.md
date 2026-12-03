# AGENTS.md — cs2aim

Single entry point for coding agents and parallel worktree workers. Read
`GOAL.md` for hard rules, `SPEC.md` for interfaces, and `DEVLOG.md` for latest
receipts.

## Fast Inner Loop (< 2 seconds)

```sh
make -j4 verify-fast
# Full tier-3 gate before merging any lane:
make -j4 verify
```

## Parallel Worktree Swarm Rules

1. **Work strictly inside your assigned worktree and owned files.** Do not edit
   shared headers or unowned source files unless your brief explicitly assigns
   them.
2. **Never edit frozen oracle tapes or weaken `verify`.**
3. **Log every fixed divergence** as a single-line TSV file at
   `tests/divergences/<lane>.tsv` and regenerate `divergences.md` with
   `make divergences`. Never hand-edit `divergences.md`.
4. **Run foreground commands inside worker lanes;** use `scripts/gpu_run.sh` for
   detached multi-minute GPU/CPU runs so `flock` prevents GPU collisions.
5. **Measure speedups with `scripts/abba_bench.py`** (`--require-equal-digest`,
   `--repeats 3`); never accept a timing claim from a different session or with
   a changed digest.
6. **Clean negative exit:** If a mismatch originates outside your owned files,
   stop cleanly, report the exact frame and intermediate diff, and do not hack
   around the boundary.

## Lane Management (Coordinator)

```sh
./scripts/lane.sh create w1_subsys --files "src/subsys.c"
./scripts/lane.sh status
./scripts/lane.sh merge  w1_subsys --gate "make -j4 verify"
./scripts/lane.sh clean  w1_subsys
```

## Steerable Surface (Mandatory on RL Updates)

Every training or campaign update must report:
1. Full end-to-end funnel from `t=0` on fresh held-out seeds
2. 3 decoded raw failure episodes whenever a milestone stalls
3. Every active crutch or simplification still in play
4. Host vs GPU utilization, VRAM, and temperature

## Track Notes (`clean-c-cuda`)

- Document compiler flags (e.g., `-ffp-contract=off`, `-Wframe-larger-than=4096`),
  local oracle probe binary path, and cold-storage `restic` mount commands here
  as soon as Phase 1 is complete.
