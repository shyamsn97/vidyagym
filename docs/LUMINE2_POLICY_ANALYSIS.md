# Lumine 2 vs. Dexter-1 vs. NitroGen: a live PC policy for VidyaGym

Research and design note · 2026-12-14 · [Lumine 2 repository][repo] ·
[Technical report, v1][paper] · [Weights][weights] · [Gameplay dataset][data]

**Start with Lumine 2 as a frozen keyboard-and-mouse baseline, not as our
first RL training job.** It is the closest of the three releases to the agent
we want: give it a goal, show it a running game, and let it alternate between
moving through the world and operating menus. For our existing Risk of Rain 2
(RoR2) demonstrations, train a smaller policy directly on the recorded
controls in parallel. Use Dexter as the reference for precise pointer work.
Use NitroGen if we have a real gamepad path.

The most useful result for our **one backbone vs. two heads** question is that
Lumine uses **one relative mouse representation in both gameplay and GUIs**.
It shows that two heads are not necessary. It does *not* show that learning
relative cursor movement is more data-efficient than pointing at a visible
target. Its public data contains **both** signals. That gives us a way to
test the question without first training two foundation models.

This is a review of released source, model cards, papers and the local
VidyaGym code. Performance numbers below are the authors' measurements, not
our runs. Proposed experiments and interfaces are marked as such. Upstream
code links follow `main`; record revisions before reproducing a run.

**Reading paths:** [How the live loop works](#the-real-time-claim-with-the-clocks-separated) ·
[Public training data](#the-dataset-may-be-the-best-starting-asset) ·
[Controlled results](#controlled-tasks) ·
[VidyaGym timing](#decision-labels-are-not-necessarily-transition-labels) ·
[Two-head experiment](#b-one-compact-backbone-test-two-output-designs)

## 1. What each model actually decides

Consider “open the inventory, move an item, close it, and resume navigating.”

**Lumine 2** can in principle do the whole sequence from one instruction.
The game prompt describes bindings. The model sees subsequent screenshots,
emits key states and relative movement, and can preserve a decision across a
menu transition. The same movement command turns a camera or moves a cursor
depending on what the game is doing. The model must recognize that change
and predict the right displacement. There is no separate absolute pointer
output. Its *thinking mode* is unrelated to VidyaGym's `cursor_mode`.

**Dexter-1** is the specialist for “drag this item into that slot.” It can
re-aim using a crop around the cursor and recent mouse history. Someone else
must choose the item, issue the subgoal, handle keyboard shortcuts and decide
what to do if the move fails. The released network cannot walk back into the
world with WASD. Adding those outputs is a new training problem, not a LoRA
configuration switch.

**NitroGen** predicts a plausible short controller sequence from what the game
looks like *right now*. It might navigate the same inventory with a D-pad if
the game supports that interaction, but cannot be instructed which item to
move. Two identical frames with different objectives give it no visual way
to distinguish those objectives. It is a useful test of how much behavior
is predictable without a goal or memory.

These are **policies**, not world models. They produce controls, not next
frames, rewards or terminations. None needs a learned simulator for its
first behavior-cloning (BC) or live evaluation run.

## 2. Lumine 2, from one frame to the next

### The forward pass

The [checkpoint config][config] and [serving design][architecture] describe
a Qwen3.5-9B vision-language model, with a 4,096-wide text backbone. Each of
eight groups contains three Gated DeltaNet recurrent layers and one full
attention layer. The recurrent state has fixed size; the eight attention
layers still have a growing key/value (KV) cache. The paper trains and
serves with a 128K-token budget. The config's larger positional limit is
not a measured live context length.

1. The client supplies a stable game prompt, bindings, task and a 1280×720
   screenshot. A frame contributes 880 visual tokens. At 5 frames/s that is
   4,400 visual tokens/s, or 105,600 for 120 frames before text and history.
2. In **Adaptive Thinking**, the first generated token starts either an
   action or a short reasoning passage followed by an action. The deployed
   default forces a reasoning turn on step 120 if the preceding 119 turns
   contained none. **Instant** produces actions only. These are two modes
   of the same released model, not two independent networks.
3. The language decoder writes a structured action using five added special
   tokens: two delimiters each for reasoning and action, plus a field
   separator. The server can constrain action tokens with a grammar. The
   client parses the result before dispatch. No free-form text is typed
   into the game.

The output is closer to a short input recording than a single Gym action.
In the [client protocol][parser], one 200 ms decision contains:

- **One** signed integer `dx dy wheel` total. Positive X is right, positive
  Y is down. X/Y are raw relative counts, not screen coordinates or degrees.
  The accepted bounds are ±10,000 on each axis and ±120 for wheel.
- **Six** sets of held keys/buttons, each lasting 1/30 s. The vocabulary
  includes 85 controls, including `LB`, `RB`, `MB`. A repeated key stays
  held. An omitted key is released. An empty set is meaningful.

For example, a total of `(100, -5, 0)` and key sets `W Shift`, `W Shift`,
`W`, `W`, `W`, empty means move for five slices, with Shift for two, then
release. The client distributes X as `[17,17,17,17,16,16]` and Y as
`[-1,-1,-1,-1,-1,0]`. The mouse keeps moving even in the empty slice.
This is **5 Hz visual feedback, 30 Hz scheduled key states**. It cannot see a
change halfway through the chunk and revise the last three slices. It also
cannot represent a mouse sweep out and back within the same chunk: the
two displacements cancel.

**Source-level integration trap.** At review time,
`client/.../action_protocol.py::split_evenly` preserves signed remainders.
The [server validation helper][validator] instead divides X/Y by six and
truncates toward zero; `validate_action_reply` uses that parser for
validation, not playback. Using its returned slices as training labels
would turn the above totals into `(96, 0)` even with six key sets. Both
accept one to six sets; padding short replies also differs. Use the
client's execution semantics for replay, emit all six sets in training,
and test signed totals, short inputs and empty sets against a pinned version.
This discrepancy does not imply that the normal client loses movement.

### Why the memory fits, and what it forgets

[SASH][architecture] means Sliding-And-Sawtooth Hybrid. It is a way of
organizing a single context, not a searchable database or a learned map.
The protected system prompt comes first. Two histories follow:

- **Recent:** append observation/action turns until a reasoning event.
  With the default trigger this holds **up to** 120 frames (24 seconds).
  It is not a rolling guarantee of the last 24 seconds.
- **Episodic:** save only the observation, reasoning and action at the
  decision boundary. Clear the entire recent segment, then start again.
  Keep the newest 15 such episodes, evicting the oldest one at a time.
  [ReasoningHistory.append_turn][history] does not deduplicate repeats.
  Instant mode instead rolls over 135 recent frames without this store.

For example, if the agent makes a decision at a fork, then reasons again
after opening a menu, the two decision frames can survive while the route
between them disappears. At the paper's mean 11.84 s between reasoning
events, 15 slots are on the order of three minutes, not a durable record
of a 20-hour run. Frequent repeated decisions shorten that span further.
An unmarked landmark can disappear at the very next reset.

This is also a **systems optimization**. Dropping the newest attention
entries is easy; a recurrent state has already absorbed them. The engine
saves a clean recurrent checkpoint at the episodic boundary, restores it
on reset, replays only the promoted turn using cached visual embeddings,
and takes another checkpoint. On eviction it compacts attention entries
and adjusts multimodal rotary positions. It cannot exactly subtract an old
episode from the recurrent state. [Appendix B.1][paper] audits that
approximation on a 2,175-turn replay, not a proof of identical behavior
over arbitrary sessions. Compaction runs after the reply, overlapping
client execution.

**What to copy:** train the policy with the same history it will see at
inference. Keep a small set of visually grounded decisions and measure
whether they improve return visits and recovery. Do not start by porting
the KV kernels. In a small student, first compare recomputing a short
history against a compact recurrent state and a few stored visual features.

### The real-time claim, with the clocks separated

The [scheduler][loop] pipelines one inference with one executing batch. In
steady state it waits for both the pending reply and prior execution, captures
the **next** observation just before dispatching the returned batch, and
runs inference for that observation while the batch executes. An early
reply waits; a late one creates a gap. At a nominal 200 ms cadence, a
100 ms server response can therefore still start acting on a roughly
200 ms old frame. That next observation cannot yet show the effect of the
batch about to start. This matters for feedback and training alignment.

The [handoff configuration][handoff] distinguishes finishing six slices
from releasing all keys. Default handoff releases designated movement keys
if the reply is late; other holds can bridge up to another 100 ms. Optional
adaptive handoff can extend profiled continuous movement under constraints.
Never count a repeated hold as a second click or replay a mouse delta to
fill a gap.

The authors report three different experiments ([§6.2 and Appendix B][paper]):

- **Controlled:** 20 output tokens at ~123K context on RTX 5090 D v2:
  745 ms BF16 baseline → 402 ms with multi-token prediction (MTP) and
  CUDA graphs → 232 ms with FP8 weights and a draft shortlist → 156 ms
  with FP8 KV, fused kernels and precompilation. Peak allocated inference
  memory was 14.1 GB. The final one/two H100 NVL figures were 100/73 ms
  before network transport. These are not generic `generate()` timings.
- **Live co-rendering:** with Genshin Impact at 30 FPS on the same 5090,
  SASH routine actions averaged 136 ms, p99 187 ms, 99.6% within 200 ms.
  A plain 135-frame window averaged 185 ms with p99 229 ms. SASH helps
  because typical context is much shorter, not because long context is free.
- **Reasoning:** a 65-token turn averaged ~350–475 ms across context lengths
  on that shared GPU, ~201–255 ms on one H100 and ~172–184 ms on two.
  The game keeps running. “99.6% on time” is **not** an all-turn guarantee.
  Long-story evaluations used a separate RTX 3060 game client and remote
  H100 inference with FP8 weights and **BF16 KV**, unlike the fast default.

The MTP head drafts three tokens and the main model verifies four positions
together. It accelerates serial text generation; it is **not** the six-slice
motor decoder. LoRA may change draft acceptance. Recheck latency and output
validity after merging an adapter and after quantization. Training memory
cannot be estimated from inference VRAM.

## 3. What they trained, and what we can reproduce

### Supervision, not RL

The [report, §§4–5][paper] describes two supervised stages with `ms-swift`,
128K packing, BF16, full activation recomputation, AdamW and an auxiliary
one-layer MTP loss weighted 0.1. It is neither a LoRA result nor a
demonstration of improvement from PPO.

**Stage 1 — learn to act.** 399.2B tokens: 343.6B gameplay, 11.9B
instruction-conditioned gameplay, 43.4B general multimodal data and 0.3B
reasoning data. Gameplay spans three epochs over 10K+ hours. The 263 hours
of instruction examples use activity segmentation and VLM labeling/filtering.
Frames are sampled at 5 Hz, mouse deltas quantized to multiples of five,
95% of idle steps discarded and trajectories packed up to 135 observations.
On gameplay, supervise the action tokens, not the observations or system
prompt. Update vision, aligner and language model. This teaches motor control
without needing a human-written explanation on every frame.

**Stage 2 — decide when to reason and remember.** Five epochs, 32.3B tokens,
288 hours of sparsely human-annotated play in four games. Freeze vision;
update the aligner and language model. Build exactly the episodic-prefix
plus recent-segment layout used online. Mask earlier episodes from the
loss. Supervise recent responses, including the first token that selects
whether to reason. Annotation placement thus supervises both *when to
deliberate* and *which moments survive memory compaction*. Plain teacher
actions provide neither label.

The paper reports 256 H100s for 250 h then 21 h: **69,376 H100-hours**
by multiplication. That is the development scale of the reported two
training stages, not a requirement for trying the checkpoint. Treat the
released [server and client][repo] as an inference distribution. The
paper gives a recipe; the public files do not constitute the entire
training mixture, an end-to-end trainer or an RL harness.

### The dataset may be the best starting asset

The [dataset card][data] lists 7,689 recordings, 8,788.6 h, 134 games,
3,023 TAR shards, ~41 TB, no predefined splits. The HUD is Chinese.
The paper describes an additional 2,000 h for four focal titles. Do not
assume all training recordings, instructions or human reasoning labels are
included. The documented per-recording files are:

- `key.mp4`: clean 1080p/60 Hz gameplay.
- `key.macroEvents.jsonl`: millisecond-timestamped key/button down and up,
  relative movement and wheel events. This is the policy's control source.
- `key.mouseMoveToMacroEvents.jsonl`: absolute cursor positions in recorder
  space, sometimes wheel events. **Not used to train Lumine 2.** This is
  another view of the same mouse, not another set of movements to apply.

The published folders include `counter_strike_2`, `sid_meiers_civilization_vi`
and `the_sims_4`. I did not find RoR2, Balatro, Slay the Spire or Football
Manager in the 134-folder list. Absence here does not prove a model never
saw a title in other data. Use target-game demonstrations for evaluation.

**Proposed first data probe:** inspect one shard of a menu-heavy game and
one of a game with frequent camera/menu transitions. Split by recording
before making windows. Recover held state from events *before* each window,
accumulate deltas only inside it, and count wheel events once. Verify
video/input alignment and overlays of the recovered pointer at clicks on
multiple scenes. Transform positions through the capture rectangle, crop
and resize; never divide raw coordinates by the resized frame dimensions.
Label locked/free/unknown mode on a small audited subset. A stationary
cursor alone does not prove a locked camera. Mask ambiguous labels.
Retain timestamps and meaningful waits even if downweighting idle examples.

That gives us matched demonstrations for a relative-only decoder and an
absolute pointer decoder. It does **not** automatically give us Dexter
gesture boundaries, a “done/impossible” label, task instructions, rewards,
or a complete RL dataset. Reconstruct only unambiguous gestures and mask
the rest; collect goal-conditioned examples explicitly.

## 4. How strong is the evidence?

### Controlled tasks

[Table 3 and Appendix C][paper] compare the three-epoch generalist with
the later reasoning checkpoint. These are **seen** games, each under 3%
of gameplay hours, absent from reasoning supervision. Five runs per setup;
multiple operations or bosses per run in some cases.

- **Navigation:** Witcher 3 arrivals rose from 1/5 to 4/5; nearest-goal
  progress rose from 67.4% to 82.6%. Fatal falls also rose from 0% to 20%.
  Measure arrival and failures, not just distance.
- **GUI:** five fixed menu operations with five seconds each improved
  from 18/25 to 19/25. First-click precision rose from 50% to 100%
  *among episodes with a click*. The latter is not 100% task success.
  A one-trial change is weak evidence for a broad GUI advantage.
- **Driving:** Forza Horizon 5 route coverage rose from 23.3% to 29.8%,
  not a completed lap. A single-game specialist trained on the same target
  recordings reached only 2.4%. The generalist also had much more total
  data and compute; this does not isolate architecture.
- **Mixed effects:** Wukong wins rose from 17/25 to 21/25, while both
  fixed-position CS2 benchmark scores fell. The authors describe repeated
  attempts to move in a scenario that disallowed movement. A plausible
  plan based on the wrong rules can hurt a previously competent controller.

These comparisons change weights, prompt and history together. Turning
`--no-reasoning` on for the released checkpoint does **not** recover the
stage-1 model or isolate the effect of SASH. A proper memory ablation
holds weights, prompt, decoding and time budget fixed where possible and
reports any changes that cannot be held fixed.

### Long runs and transfer

The [§8 playthroughs][paper] establish feasibility, not a completion
probability. The authors report Cyberpunk 2077 on Easy in 23.7 h and
Spider-Man 2 on Friendly Neighbor in ~23 h. Both titles had substantial
gameplay and reasoning supervision. The latter run included **3.9 h stuck**
on a dark screen interpreted as a cutscene. The World of Warcraft run used
a guide and four human interventions. Phantom Liberty was held out, but
continued a familiar base-game save with equipment assistance; the reported
22.9 h excludes the epilogue, reached after ~12 h more play.

The release describes 35 evaluated games including 14 unseen titles, not
35 completions. On new games, unfamiliar controls, puzzles, backtracking,
inventory decisions and recovery remain limitations. For VidyaGym, log
longest stall, time to recover, interventions and success *by budget*.
A video with an eventual success and a policy that reliably succeeds within
two minutes answer different questions.

## 5. What Dexter and NitroGen buy us instead

### Dexter-1 0.8B: direct visual pointing

[Dexter's model card][dexter] and [release post][dexter-post] describe
Qwen3.5 via Holo 3.1 0.8B, trained with BC and contrastive learning on
hundreds of hours of human and synthetic interaction (~1.5B tokens).
A single pass consumes a concrete instruction, current and ~200 ms older
frames, cursor-centered magnification, two seconds of mouse states and
four learned tokens. The outputs are task status, pointer and gesture.

In [the PyTorch policy][dexter-code], `PointerHead` scores image tokens
using action and prompt queries plus spatial positions. It selects a
full-frame region, uses crop detail if it covers that region, and computes
a local weighted position. `StepExpert` selects move, hold, click, double
click, right click, scroll up or scroll down, masking incompatible choices
while held. Four mouse states spaced ~33 ms apart give a **nominal** 133 ms
per prediction. That is not a guaranteed 7.5 Hz deployment rate. The
authors report ~200 ms frame spacing on a 4090-class setup and ≥700 ms per
step on local Mac inference.

This head has a strong geometric bias: “that button, there” remains a
meaningful target regardless of initial cursor position. Lumine must also
estimate how far the cursor moves per count, and its [FAQ][repo] explicitly
warns about resolution, sensitivity and acceleration. Dexter still needs
accurate crop geometry and state history. Its weaknesses include stopping,
prompt sensitivity and multi-step tasks. Reported **92.1% HardBench and
98.9% ComponentBench** are the authors' *planner + Dexter harness* results,
not Dexter alone or the same tasks as Lumine's menu benchmark.

For a compact dual-mode student, Dexter is a reasonable initialization
if pointer performance matters. The 9B and 0.8B models sharing an architecture
family does not make their heads or adapters interchangeable. Preserve the
UI path, then test whether the visual features transfer to navigation.

### NitroGen ~493M: generating a trajectory of controls

The [NitroGen paper][nitro-paper] adapts GR00T N1 without its language
and state encoders. SigLIP 2 turns one 256×256 RGB frame into 256 visual
tokens. A diffusion transformer jointly refines 16 future controller states:
one token per noisy action, self-attention across time, cross-attention to
the image, then an MLP per position. Conditional flow matching trains it
to move noise toward demonstration chunks. The paper uses 16 integration
steps at inference. **Sixteen solver updates are not sixteen new frames.**

The [checkpoint card][nitro] specifies 17 buttons plus four stick axes;
the paper's benchmark description lists 16 buttons plus four axes. Read
the checkpoint tokenizer and [playback mapping][nitro-play], not a
hardcoded width. The runner steps through the returned chunk before asking
again. At 60 game steps/s and repeat one, 16 steps span ~267 ms of game
time; that says nothing about wall-clock inference. The paper pauses the
game between decisions and leaves asynchronous live evaluation for later.

Pretraining used ~40,000 h across 1,000+ games. Unlike Lumine's direct
input logs, NitroGen recovered labels from visible controller overlays,
masked the overlays and filtered inactive chunks. In two held-out games,
fine-tuning beat scratch by 10% and 25% **relative on average**; the often
quoted 52% is one task category, not a universal gain. These are useful
transfer results, not evidence of instruction following or end-to-end play.

The transferable idea is to predict coordinated future actions, not to
treat a stick as a mouse. Stick deflection typically controls a *rate*;
mouse motion is a *displacement*. Dead zones, acceleration, sensitivity,
camera limits and game bindings matter. Thresholding an analog stick into
WASD also loses magnitude. If the environment cannot consume a real pad,
evaluate a chunked keyboard/mouse student rather than calling a lossy
translation a native NitroGen baseline.

**Release constraints:** Lumine code/weights and Dexter weights are Apache
2.0 per their releases. The Lumine dataset is CC BY 4.0 for author-created
materials, not a grant of publisher rights. NitroGen's model card links
an [NVIDIA noncommercial license][nitro-license]; check terms before any
commercial use. [Lumine2-EN][english] is recommended for English HUDs but
was less thoroughly evaluated. All headline Lumine results use the original
checkpoint. Record checkpoint, prompt and HUD language separately.

## 6. The VidyaGym compatibility audit

### What the current recordings mean

The [standard action space](../vidyagym/gym/input_space.py) supports both
camera angles and normalized cursor targets, held keys/buttons and scroll.
The [host input tracker](../vidyagym/runtime/input/protocol.py) turns degrees
into signed counts with configurable inversion and remainder handling.
`cursor_mode` is an **action/config choice**, not proof the game reports
pointer lock. Per-package controls and bridge implementations still matter.

Two local generated examples illustrate why the action schema alone is
insufficient. These are snapshots, not guaranteed files in a fresh clone:

- `examples/ror2/stage_out_1211_1642/vidyagym-ror2/`: the manifest uses
  `period`, 8 Hz, `capture_at: 0.5`, 960×540 window, 480×270 observations,
  `discretize: false` and bridge input. `src/vidyagym_ror2/teacher.py`
  consumes privileged paths and threat data and outputs held controls and
  floating-point angle changes. `bridge/PlayerInput.cs` distributes pending
  look motion over game frames. This is **not** raw mouse-count data, not
  automatically 11 bins, and not a sequence of six independently timed keys.
  A pixel student cannot necessarily infer a path hidden behind terrain.
- `examples/balatro/ante1_out/vidyagym-balatro/`: `src/vidyagym_balatro/plugin.py`
  uses `click: Discrete(len(CLICKS))`, and the manifest waits for `ready`.
  A click ID is not a cursor trajectory. This example cannot by itself
  supervise Dexter's pointer history, hold/release or precise timing.
  Record actual pointer actions on a cursor-enabled task. If a semantic
  teacher is converted using UI geometry, identify those synthetic labels
  and keep geometry out of the deployed pixel actor.

### Decision labels are not necessarily transition labels

The [v2 recorder](../vidyagym/data/recorder.py) retains `T+1` observations
and `T` requested actions, rewards and flags. `RecordVideo.step` encodes
the **argument** to `step()` against the previous observation. Its `t_s`
uses elapsed monotonic time around step returns, not per-event application
times. It does not serialize a human instruction or a raw substep stream.

In [VidyaEnv's period path](../vidyagym/gym/env.py), reset starts a no-op
period. `step(a0)` joins that period, evaluates its held action and, if the
episode continues, starts `a0` before returning. `step(a1)` joins the `a0`
period. If that period terminates, `a1` is never started. This yields two
different correct questions:

1. **BC:** “Given what the teacher saw, what did it request?” Keep the
   decision observation with its requested action. Track pending actions
   as context and mark dropped or never-executed requests.
2. **Dynamics and credit:** “Which input was active when this observation
   and reward were produced?” Join by episode, agent, period, timestamps
   and acknowledged action sequence where available. Model the pending
   queue explicitly for delayed control. Do not assume the last request
   caused the returned outcome or blindly shift every dataset by one row.
   `ready` and `lockstep` have different ordering.

The 8 Hz period is 125 ms. At nominal half-period capture, an observation
can already be ~62.5 ms old at return, before render/capture lag. A
decision based on it can wait another period before application. Measure
**frame capture → first applied input**, not just GPU duration or average
FPS. The [clock](../vidyagym/gym/clock.py) is elastic, so measure actual
intervals. Wrapping Lumine's scheduler around an already pipelined Gym
loop risks adding another delay.

The existing [DecisionEnv](../vidyagym/train/transfer.py) requires an
integer `step_hz / control_hz`, splits deltas, holds keys and clears
configured taps after the first inner tick. `8 / 5` is not integral.
Even `30 / 5 = 6` does not represent six *different* key sets with that
repeat operation. Six calls to the current 8 Hz environment would nominally
consume **750 ms**, not 200 ms. Upsampling video cannot recover missing
button edges or cursor positions.

### A proposed adapter boundary

Keep Gym reset, rewards and evaluation. Give **one** executor ownership of
the input clock. Use the [Lumine API][api] for inference only; do not also
run a competing desktop input client. One server owns one history. Send
the same system prompt plus the current frame; earlier messages are
ignored. A prompt change, idle expiry or `POST /reset` clears history.
Concurrent requests return 409. Isolate sessions per active POV and reset
on episode change. Rewriting the prompt every step to include changing
state would silently erase the memory being tested.

For a Linux/Proton evaluation, keep the model server in a separate Python
environment. The [release requirements][repo] list Python 3.13 for the
server and NVIDIA SM89, SM90 and SM120 paths; the standalone Linux desktop
client is experimental. An A100 (SM80) is not a listed target. Start with
one H100 and one POV if reproducing the remote setup. Measure transport
and JPEG overhead on our network; the paper's ~7 ms is not a cloud SLA.

For a faithful live test, collect high-resolution frames and schedule
timestamped substeps in a capable bridge or single dedicated input worker.
Use a restricted, supervised single-player environment if desktop input
is necessary. Do not send unsupported keys. Record any dropped action,
release held inputs on interruption, and clear old work on reset. If a
request is dropped, remember the server may still have stored the action
it *predicted*; resynchronize or reset rather than pretending it executed.

Proposed trace extension, separate from the existing v2 transition arrays:

- **Decision:** episode/agent/decision IDs, source frame ID and capture
  time, prompt revision, objective, known pointer mode or unknown, previous
  applied controls and outstanding requests.
- **Request:** model revision, inference start/end, raw action fields and
  unit tags (`counts`, `degrees`, `window_xy`, `wheel_ticks`), predicted
  slice offsets, validity and reason for rejection if any.
- **Execution:** actual held states and edges, observed cursor positions,
  scheduled and applied timestamps, sequence acknowledgements, frame bounds,
  calibration ID, handoff policy and outcome interval. Mark unobserved
  fields missing. Keep teacher-only information in a separate channel.

Calibrate each input path with isolated signed horizontal/vertical moves,
a held key, a tap, scroll and a drag. Verify the sign against observed
movement. A host-driver default is not proof of the bridge's pitch sign.
Never sum absolute positions or repeat a total delta per slice. For old
8 Hz traces, train a native 8 Hz target, or label approximations explicitly;
do not claim exact reconstruction of 30 Hz supervision.

## 7. What I would train and how I would choose

**Proposal, not a shipped feature.** Start with two separate questions:
does the released 9B agent work on our tasks, and can we train a compact
student from our teachers? An expensive agent that fails a particular task
can still be a useful reference, but is not automatically a better teacher.

### A. Frozen reference and a small BC control

1. Run the original Lumine model with the correct bindings and a stable
   objective. Compare Instant and Adaptive on matched starts. For English
   HUDs include EN as a separately named variant. Use native scheduling
   only after the adapter passes timing tests. Login, resets and game
   configuration are outside the policy task.
2. Train the existing [VidyaPolicy](../vidyagym/train/policy.py) as a
   **pixels-only** baseline at native 8 Hz. Explicitly project away `state`
   and `info`; otherwise the default extractor can use numeric state.
   Its default 64×64 CNN and [shuffled BC](../vidyagym/train/bc.py) with
   cross-entropy/MSE are useful controls, not a sequence VLA trainer.
3. Run unmodified Dexter on short, instructed GUI tasks with real mouse
   feedback. Separate an oracle subgoal benchmark from planner-selected
   subgoals. Do not rank a planner-assisted result against an autonomous
   full-stage result. Treat NitroGen as out of scope for a task without a
   validated gamepad interface.

### B. One compact backbone, test two output designs

Use a goal, current and earlier frames, elapsed time, previous applied
actions and any known pending controls. Keep the same visual backbone,
resolution, history, data splits and compute budget in both variants:

- **Relative-only:** common held-key/button predictions, wheel and a
  relative movement predictor for every screen. Use calibrated counts
  for raw PC data; don't silently mix in degrees. This tests Lumine's
  representation without confusing the result with 9B-scale pretraining.
- **Routed:** share the keyboard path, including UI shortcuts. For locked
  camera scenes predict signed look deltas. For free cursor scenes use
  Dexter's spatial target and gesture path. Only one component owns mouse
  buttons/scroll per step. Use a known mode when legitimately available;
  otherwise train a mode classifier and report predicted vs. oracle mode.
  Mask inactive losses and stop a pending chunk when the mode changes.

Use a matched from-scratch head comparison to isolate representation, then
measure the practical benefit of retaining Dexter's pretrained pointer.
In the **RoR2-only** pilot, both designs reduce to relative look; it cannot
answer the two-head question. Include a real mixed gameplay/menu task and
vary starting cursor position, resolution and UI scale. Test returning
to gameplay with no stuck button. Compare one-step prediction to a short
chunk that replans after the first step, as a separate NitroGen-inspired
ablation.

**LoRA order:** freeze the visual backbone, train new control/history
projections and heads first, then compare with a low-rank adapter on the
shared backbone. A reasonable pilot is rank 8 vs. 16 at equal sample
budget, not a claimed optimal setting. Keep an untouched Dexter checkpoint
and replay licensed pointer examples to detect forgetting. The release
does not imply access to its original training corpus. If a shared adapter
damages pointing, try separate adapters before duplicating the backbone.

Use per-control masked binary losses for held states, a signed binned or
continuous distribution for look, spatial target and gesture losses for
pointer examples, and status loss only when labeled. Separate “no input”
from missing input. Do not train unobserved substeps, gestures or goals
as zeros. Re-query the scripted teacher on student-visited states where
possible, especially after a missed turn or failed interaction. Evaluate
whether additional history resolves ambiguity before scaling the model.

**Alternative: adapt Lumine itself** if frozen runs show useful task
progress and faithful 200 ms targets exist. Start with Instant-mode
action-token SFT on short contiguous windows, with prompt and image
tokens masked. Check serialization, decoding and latency before expanding
context. Action-only labels in Adaptive mode can train away the memory
trigger. Preserve a base checkpoint and separately test sparse annotated
decision boundaries and retained-history masking. Do not assume LoRA or
its merged weights are supported by the custom serving engine without a
load-and-replay test.

### C. RL after the policy can act

The [current PPO loop](../vidyagym/train/ppo.py) expects per-step actor
log probabilities, value estimates and replayable observations. It cannot
directly optimize any of these three inference servers.

- **Compact student first:** add a value head, keep actor inputs identical
  to deployment, start with critic warm-up and a frozen BC reference.
  Store the sampled action, active mask, history, pending controls and
  old log probability. Recompute probabilities under identical masks;
  include the mode only if sampled. A deterministic pointer soft-argmax
  is not a sampled action density. Use an explicit spatial distribution
  or freeze that branch initially.
- **Chunks:** if the whole chunk is committed, treat it as one decision
  with discounted substep rewards and bootstrap by `gamma^k` for `k`
  executed ticks (zero bootstrap on true termination). If only the first
  action is committed, train RL on that sampled decision and use the rest
  as auxiliary BC targets. Include the delay queue in state; do not
  reward a discarded prediction as if it ran.
- **Lumine:** token-level policy optimization needs the actual sampling
  distribution, including grammar masks, context and truncation rules.
  The public action string is insufficient. **NitroGen:** flow matching
  loss is not a PPO log probability. Distilling successful, validated
  rollouts into the student is a simpler first test for both.

Start in the real environment. Only introduce imagined trajectories after
the world model responds to alternative actions and predicts validated
reward/termination on held-out real runs. Compare with a real-only policy
at equal real interaction budget. Keep final scoring in the real game;
see the [world-model action contract](WORLD_MODEL_DESIGN.md#3-actions-one-interface-different-meanings).

### D. Decision gates for the first experiment

1. **Trace correctness:** replay synthetic signed totals, a short tap,
   a hold across chunks, a drag and a reset mid-command. Require exact
   event order and totals, no cross-episode holds and explicit labels for
   unexecuted requests. Verify video alignment with isolated actions.
2. **Live feasibility:** separately report capture-to-first-input p50/p95/p99,
   inference time, cadence, missed deadlines, discarded actions and longest
   stall for routine vs. reasoning turns. Target ≥99% of routine predictions
   ready by their handoff deadline at 1× on the chosen hardware. Report
   all-turn misses too. Do not conflate 125 ms and 200 ms budgets.
3. **Behavior:** start with a paired pilot of 20 unseen starts per task,
   then size a confirmation run from the observed variance. Group splits by
   recording, seed and map/layout before sampling windows. Match wall-clock
   limits, not step counts: the local `activate` cap of 960 steps is nominally
   120 s at 8 Hz but 192 s at 5 Hz. Verify reset equivalence and report
   raw counts and paired uncertainty, not just training loss.
4. **Score separate skills:** RoR2 `activate`, `charge` and `stage_clear`
   are different objectives. Report completion, time, deaths and stalls.
   For UI, report first-click accuracy, success including non-clicks, drag
   completion and recovery. For mixed tasks, report successful return to
   gameplay and wrong-mode events. Track GPU-seconds per successful episode.
5. **Choose the simplest model that passes.** Keep relative-only if it
   matches pointer accuracy and latency under layout changes. Keep routing
   if it improves interaction success without a gameplay regression. Prefer
   the frozen 9B model for long tasks only if it wins on time-bounded
   completion at acceptable cost. If none can find an unseen objective
   from pixels, investigate observability and memory before RL.

The first useful deliverable is a **timing-verified, pixels-only comparison
on real tasks**. The key opportunity is to use Lumine's dual-recorded mouse
data to decide whether Dexter-style pointing earns its extra complexity,
while using our own teachers for the actions and rewards the public
recordings cannot provide.

[repo]: https://github.com/LumineResearch/Lumine2
[paper]: https://arxiv.org/html/2612.02332v1
[weights]: https://huggingface.co/LumineResearch/Lumine2
[config]: https://huggingface.co/LumineResearch/Lumine2/blob/main/config.json
[english]: https://huggingface.co/LumineResearch/Lumine2-EN
[data]: https://huggingface.co/datasets/LumineResearch/Lumine2-data
[architecture]: https://github.com/LumineResearch/Lumine2/blob/main/server/docs/ARCHITECTURE.md
[history]: https://github.com/LumineResearch/Lumine2/blob/main/server/sash/protocol/reasoning_history.py
[api]: https://github.com/LumineResearch/Lumine2/blob/main/server/docs/API.md
[validator]: https://github.com/LumineResearch/Lumine2/blob/main/server/sash/protocol/action_validation.py
[parser]: https://github.com/LumineResearch/Lumine2/blob/main/client/lumine2_client/model/action_protocol.py
[loop]: https://github.com/LumineResearch/Lumine2/blob/main/client/lumine2_client/run.py
[handoff]: https://github.com/LumineResearch/Lumine2/blob/main/client/docs/CONFIGURATION.md
[dexter]: https://huggingface.co/SteelmanLabs/Dexter-1-0.8B
[dexter-post]: https://steelmanlabs.com/blog/dexter-1-08b
[dexter-code]: https://github.com/Steelman-Labs/dexter/blob/main/server/src/dexter_model/policy.py
[nitro-paper]: https://arxiv.org/html/2601.02427
[nitro]: https://huggingface.co/nvidia/NitroGen
[nitro-play]: https://github.com/MineDojo/NitroGen/blob/main/scripts/play.py
[nitro-license]: https://developer.download.nvidia.com/licenses/NVIDIA-OneWay-Noncommercial-License-22Mar2022.pdf
