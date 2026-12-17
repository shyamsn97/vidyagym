# VidyaGym: verify the episode you show

**Implemented workflow.** This applies the [lean platform design](LEAN_DESIGN.md) to environment creation. `vidyagym verify` records scored teacher attempts by default. Use `--require-media` to make complete footage mandatory, or `--no-forensics` to skip recording.

Keep one skill, one implementation of each check, and one source of evidence for each scored episode. The agent decides **what to try**. VidyaGym measures **what happened**. The launcher limits **how long it can run**.

The most important deletion is a second teacher playthrough that exists only to make a video. A user should be able to open the recording and see exactly what earned the reported result.

## What the last RoR2 run taught us

The previous timed-out build produced three useful, different observations:

- Commando activated the teleporter in 395 decisions on seed 1500. That proves activation, not stage completion.
- On the default Rainstorm setup, seed 7 reached 100% charge but the boss survived and Commando died. That is a loss.
- Huntress cleared a stage on Drizzle with starting gear. That demonstrates a configurable path through the whole task, not a default win.

Cold qualification also flagged sprint, interact and equipment. It did not observe an effect under the conditions it tried. That is not enough to distinguish a broken binding from an empty equipment slot. The job timed out without a passing final report or the requested video.

These are observations from one build, not a benchmark or an estimate of how fast the next build will be. The design has to preserve all four facts without turning them into a single misleading “passed” or “failed.”

## Where the work goes

**The skill owns judgment.** Keep a short [SKILL.md](../.agents/skills/vidyagym/SKILL.md) with the build loop and links to focused references. Put engine discovery, game-specific controls, teacher strategy, experiment selection and visual review there. Use workspace `NOTES.md` for the plan, decisions and limitations. No parser should depend on its headings. Speedup and training stay opt-in.

**The game package owns game semantics.** Its bridge applies real controls and reports native observations. Its task defines rewards, terminal events, authentic defaults and any shorter verification profile. Its teacher implements strategy. If a conditional control needs special setup, the package supplies the setup and a native observation to measure. The library should never know what a teleporter is.

**The library owns measurement.** [verify()](../vidyagym/run.py) remains the entry point. Qualification checks the live environment. The recorder observes the evaluated episode. Package checks validate files, provenance and freshness without playing the game again. CLI text and JSON describe the same verdict.

**The launcher owns resources.** Provision, set a deadline, run the agent, enforce a bounded handoff to verification, sync even on failure, release the GPU. It must not know the media filenames, parse agent prose, or decide whether gameplay was convincing. The same package must be verifiable locally without Codex or Modal.

## One workflow, two kinds of testing

```mermaid
flowchart TD
    A[Agree on objective and evaluation cases] --> B[Build and check on attached host]
    B -->|Defect| B
    B -->|Ready| C[Compare teacher candidates]
    C -->|Improvement worth testing and time remains| C
    C -->|Select best tested version| D[Cold verify selected package]
    D --> E[Score each episode and record it as it runs]
    E --> F[Report checks, outcomes and media together]
    F --> G[Review visuals and deliver or report gaps]
```

1. **Plan before coding.** Write the full objective, verification objective, required controls and their preconditions, teacher targets, development cases and separate held-out cases. Specify which failures block delivery. Do not invent a generic win-rate threshold for every game.
2. **Check the wiring early.** Run `vidyagym qualify <id>/<task> --no-validity -o attach=true` against the running host before long trials. Use `--only` for affected checks after a fix. Exercise override resets and conditional controls. This is a development diagnostic, never a substitute for a clean install.
3. **Tune on the attached host.** Save a working baseline. Compare candidates on the same scenarios, including the full default. Rank native wins before progress, and progress before shaped return. Reject regressions in short-objective success or visual quality. Preserve losses and sample counts. Use held-out cases to report competence, not to select a lucky seed.
4. **Freeze a candidate.** Stop when targets are met, progress stalls, or the next trial cannot fit. Save the best compatible source and its results outside the package. A single-file checkpoint is sufficient only if the teacher is the sole changing file. Otherwise preserve the matching package revision. Never pair an old teacher with an incompatible bridge.
5. **Verify once on the normal path.** Stop the attached host and run `vidyagym verify ./vidyagym-<id> --require-solvable --require-media`. A cold build proves reproducibility. Review the motion strip, contact sheet and relevant POVs. Retry only after a specific defect is repaired. A changed source fingerprint requires new evidence; an edit to workspace notes does not.

The attached control check and the cold check intentionally overlap: one catches errors cheaply, the other proves a fresh machine works. Replaying the teacher solely for screenshots proves neither.

## First implementation: make capture a spectator

Previously, [validity.py](../vidyagym/gym/qualification/validity.py) scored the teacher and [Qualification.teardown](../vidyagym/gym/qualification/runner.py) then ran a different episode with seed 501, a 240-step cap and no merged `verify_options`. A 240-step clip cannot show a 395-step win.

[Rollout and Episode](../vidyagym/gym/rollout.py) own `reset` and `step`. The teacher path preserves teacher reset, action encoding and per-agent handling. [EpisodeRecorder](../vidyagym/gym/qualification/forensics.py) observes that path:

- At reset, start capture and note task, applied options, seed, source identity and attempt number.
- After each step, stream presented video, sample frames and record the applied action, step index and time. Derive aim statistics and POV checks from the same stream. Bound memory; do not keep every full-resolution frame in Python.
- At episode end, close the encoder even on errors. Use the task's terminal outcome for both the score and the media metadata. A capture cap is not a game termination. Label partial video with its step range.
- For multiple attempts, retain every score and identify the exact attempt shown. Prefer the first qualifying win; if none wins, retain a labeled failure for diagnosis. Report recording errors independently. Never silently play again until the footage looks good.

Keep standalone `forensics` for explicitly requested recordings and optional speed sweeps. Those are separate experiments, not proof of an earlier win. Keep the recorded-trace path for teacherless packages, including integrity, provenance and replay checks.

## Which checks should block?

- **Required:** real reset and step behavior, valid spaces, changing pixels for pixel environments, functioning controls, honest rewards and termination, package integrity and restoration of game files. `--require-solvable` additionally requires evidence of success on the named profile.
- **Required when claimed:** lockstep, deterministic replay, accelerated stepping, distinct multi-agent views and other advertised capabilities. Report requested speed separately from measured throughput. Do not lower a threshold to rescue a build.
- **Diagnostic by default:** reward density, aim heuristics and throughput trends. Flag suspicious behavior for review. If the request explicitly requires video or smooth movement, missing footage or a failed visual audit blocks that deliverable.

For `action_effect`, retain the cheap generic comparison for ordinary controls. For a conditional control, compare a no-op and the action **in a valid context**: sprint while moving, interact in range, use equipped and ready equipment. Require a native effect such as a speed change, objective transition or cooldown. Reading the requested button back proves input delivery only. If the setup cannot be reached, report “not demonstrated” with the missing precondition; a required control still cannot pass. Start with existing plugin qualification hooks, not a new scenario language.

## One report, separate claims

Each per-task qualification JSON includes `profile`, `teacher_attempts` and `recording`. Artifact names are relative to `evidence/forensics/`, or its task subdirectory for multi-task packages. Package checks compare required media hashes, identity, profile and selected attempt. The final `verify` result combines qualification, package checks and requested evidence. A visual reviewer records a judgment separately; file existence cannot establish realism.

An illustrative handoff, **not a new result from the running build**:

> Package verified for activation. Recording: activation, seed 1500, steps 0–395. Default stage clear: 0/1. Configured Drizzle clear: 1/1. Motion review pending. Full-task competence not established.

If a default clear is a user requirement, that handoff is incomplete even if activation passes. If the encoder fails, retain the gameplay result, report missing media, and return a non-success result for a build requiring video. A replacement clip gets its own attempt identity.

## What can disappear

[build-env.sh](../examples/deploy/build-env.sh) launches one agent. It uses the actual redirected verification report to distinguish verification in progress from missed handoff. It no longer scans media, uses audit/repair markers, starts a second agent or repeats package checks. A forced handoff can verify a saved candidate but still exits incomplete because visual review is pending.

The [deploy wrapper](../vidyagym/deploy/remote.py) already separates the job deadline from the provider deadline. For a nominal 90 minutes remaining, reserve 3 minutes for sync and 20 for verification and review. That leaves **at most 67 minutes** for building and tuning, not 67 minutes of guaranteed optimization. Use the actual remaining budget. At cutoff, stop experiments and verify the saved candidate only if final verification has not already started. A timeout without a candidate is incomplete; sync diagnostics and exit. Never mark an interrupted run verified.

## Migration and acceptance tests

1. **Unify scoring and recording first.** Count resets in a fake environment. Turning recording on must add zero teacher resets. A win after step 240 must match the video, strip, seed, profile and terminal outcome. Cover an early loss, multi-agent returns, teacher reset, truncation and a broken encoder.
2. **Move evidence completeness into `verify`.** Reject stale or missing required media, preserve optional recording behavior and verify each task independently. Exercise lost traces, changed source, mismatched objectives, missing POVs and a teacherless package. Remove the duplicated shell checks in the same change.
3. **Improve conditional probes.** Test an idle button, a working contextual action, an echoed-but-broken input and an unreachable precondition. Never promote an inconclusive result to a pass.
4. **Trim guidance and the launcher.** Keep one short skill and focused references. Test cooperative completion, forced cutoff, no checkpoint, interrupted verification and sync after failure. The happy path needs one cold verification and no agent-specific marker files.

Compare before and after on the same game build, settings, seeds and hardware. Track cold launches, teacher resets, time to first structural failure, verification wall time, recording overhead, missing artifacts and held-out wins/attempts. A shorter run that hides failures or weakens the teacher is not an improvement.
