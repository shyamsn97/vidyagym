# Real-time game environments: how prior work trains agents without freezing the game

Status: research, November 2, 2026. This asks what the projects that never paused the game did,
and whether it is enough for VidyaGym. Pseudocode for every algorithm cited here is in
[REAL_TIME_ALGORITHMS.md](REAL_TIME_ALGORITHMS.md). The decision is in
[REAL_TIME_STEPPING.md](REAL_TIME_STEPPING.md): real time only. The freeze agent this document
compares against has been removed.

## Summary

- **Yes, it has been done, at the highest level.** GT Sophy trained in real time on PlayStations and beat
  world-champion Gran Turismo drivers. OpenAI Five ran the policy concurrently with the game. SIMA 1 and 2,
  Lumine, and the TrackMania `tmrl` agents all act in live games.
- **None of them ignore time; they model it.** Three things recur:
  1. A **fixed decision rate** that is well below the frame rate: 5–20 Hz.
  2. **Latency treated as part of the environment**, not hidden. The policy sees its in-flight actions,
     or is trained on data shifted by the same delay it will see live.
  3. **Asynchrony everywhere:** acting, inference and learning run in parallel, and many game copies run
     at once.
- **The distribution-mismatch worry is real and has a known fix.** Train in the same timing process you
  deploy in. Formally that is a *delayed MDP*, whose state is the observation plus the actions not yet
  applied (Katsikopoulos and Engelbrecht 2003; Ramstedt and Pal 2019; Bouteiller et al. 2021). A policy
  trained frozen and deployed live sees a shifted state distribution. A policy trained live, or trained
  frozen *with the delay simulated*, does not.
- **What real time costs:**
  - throughput is capped at 1× real time per game copy;
  - runs aren't reproducible, so evaluation is noisy;
  - slow agents collapse. RealtimeBench shows that a model that wins when paused can lose badly live.
- **Recommendation for VidyaGym:**
  - Ship a real-time mode as the default stepping mode, since it works on any game with no injection.
  - Implement it with an `rtgym`-style elastic clock, an action buffer in the observation, timestamped
    rewards and delay logging.
  - Don't control the game's clock at all. Freezing (section 5) would buy faster-than-real-time
    training and exact replay, but it needs per-game, per-platform injection and assumes a clock
    we can't count on. It was dropped.

## 1. The problem, precisely

A Gymnasium environment assumes the world waits while the agent thinks. A live game doesn't.

```text
                frames →     0    1    2    3    4    5    6    7    8
Frozen (Gym)    game         ■  ·····frozen·····  ■    ■    ■    ■    ■
                agent        o0 [ think ]         a0   a0   a0   a0   o1
                effect: a0 acts on exactly the state o0 showed.

Live, naive     game         ■    ■    ■    ■    ■    ■    ■    ■    ■
                applied      a₋₁  a₋₁  a₋₁  a0   a0   a0   a0   a1   a1
                agent        o0 [ think 3 frames ]
                effect: a0 lands on state s3, not s0, and a₋₁ kept running for 3 frames.
```

A policy trained frozen learned \(\pi(a \mid s_t)\) assuming the action acts on \(s_t\). Live, it acts on
\(s_{t+d}\), reached by the *previous* action. In control terms that's a delay in the feedback loop, which
is what destabilizes controllers. Tan et al. (2018) found that robot policies trained in a simulator without
latency "start to oscillate, diverge and ultimately fail" on hardware. In RL terms the states the agent
visits shift, so the value estimates no longer match deployment.

There are two fixes:

1. **Make training match deployment.** Train live, or train frozen with the delay simulated.
2. **Give the policy what it needs to compensate.** Add the in-flight actions and the delay to the
   observation, so that the delayed problem is Markov again.

## 2. Theory: delayed and real-time MDPs

```mermaid
flowchart LR
    KE["Katsikopoulos & Engelbrecht 2003<br/>constant or random delays become an MDP<br/>state = last obs + pending actions"]
    W["Walsh et al. 2009<br/>constant delay: simulate the pending<br/>actions with a model (MBS)"]
    RT["Ramstedt & Pal 2019 (RTMDP)<br/>exactly one step to think;<br/>state = (s, previous action)"]
    RD["Bouteiller et al. 2021 (RDMDP, DCAC)<br/>random obs/action delays;<br/>delays and action buffer in state"]
    TW["Xiao et al. 2020<br/>concurrent control: previous action,<br/>thinking time, vector-to-go"]
    SED["Valensi et al. 2024 (DEZ)<br/>stochastic execution delay;<br/>Markov policies suffice"]
    KE --> W --> RD
    KE --> RT --> RD
    RT --> TW
    RD --> SED
```

### 2.1 State augmentation (Katsikopoulos and Engelbrecht, 2003)

[Markov decision processes with delays and asynchronous cost collection](https://doi.org/10.1109/tac.2003.809799),
IEEE TAC 48(4). With a constant delay \(d\), the problem is an ordinary MDP over the augmented state

\[
x_t = (s_{t-d},\; a_{t-d},\; a_{t-d+1},\; \dots,\; a_{t-1}) \in S \times A^d .
\]

That is, the last state you saw plus every action you've sent that hasn't shown up in an observation yet.
Observation delay and action delay are interchangeable here. The cost is a state space that grows
exponentially with \(d\), so keep \(d\) small, measured in decision steps rather than frames.

### 2.2 Real-time RL (Ramstedt and Pal, NeurIPS 2019)

[Real-Time Reinforcement Learning](https://arxiv.org/abs/1911.04448),
[code](https://github.com/rmst/rtrl). The paper names the standard tricks explicitly: "pausing a
simulated environment during action selection or ensuring that the time required for action selection is
negligible". It then replaces them with the *real-time MDP*: the agent has exactly one time step to pick an
action, and while it thinks, the previous action is still being applied.

```python
class RTMDP(gym.Wrapper):
    """Any env becomes real-time: the chosen action takes effect one step later."""
    def reset(self):
        s = self.env.reset()
        self.prev = self.noop
        return (s, self.prev)                    # augmented state

    def step(self, a):
        s, r, done, info = self.env.step(self.prev)   # world moves under the OLD action
        self.prev = a                                 # new action applies next step
        return (s, self.prev), r, done, info
```

They show that standard SAC is suboptimal in this setting and derive Real-Time Actor-Critic (RTAC).
RTAC beats SAC in both real-time and turn-based settings. **Main takeaway for us:** a delay of one
decision step costs one action of state augmentation.

### 2.3 Random delays (Bouteiller et al., ICLR 2021)

[Reinforcement Learning with Random Delays](https://arxiv.org/abs/2010.02966),
[code](https://github.com/rmst/rlrd). Networks and schedulers don't give constant delays. In their random
delay MDP (RDMDP), the state is

\[
x_t = (s,\; u,\; \omega,\; \alpha)
\]

where:
- \(s\) is the delayed observation;
- \(u\) is a buffer of the last \(K\) actions sent;
- \(\omega\) and \(\alpha\) are the current observation and action delays.

With constant delays it reduces to Walsh's constantly delayed MDP. Their algorithm,
Delay-Correcting Actor-Critic (DCAC), adds *partial trajectory resampling*. Actions in the buffer that
haven't yet affected any observation can be resampled under the current policy without changing the return.
That turns stale off-policy data into on-policy data for multi-step value targets.

```python
def resample_buffer(traj, policy):
    """DCAC idea: actions still 'in the pipe' never affected the logged
    observations, so we can swap in what the current policy would have sent."""
    for t, x in enumerate(traj):
        for k, a in enumerate(x.action_buffer):
            if not influenced_observation(x, k):       # uses the logged delays ω, α
                x.action_buffer[k] = policy.sample(x)  # safe: the return is unchanged
    return traj
```

**Main takeaway for us:** log the delays. If the environment records observation and action
delays per step, delay-correcting algorithms can use them; if it doesn't, nothing can.

### 2.4 Thinking while moving (Xiao et al., ICLR 2020)

[Thinking While Moving: Deep RL with Concurrent Control](https://arxiv.org/abs/2004.06089). They start
from a continuous-time Bellman equation in which the next action is computed while the previous one is
still running. Value learning stays convergent if the Q-function is conditioned on:
- the previous action;
- the action-selection time \(t_{AS}\);
- or "vector-to-go", the part of the previous action still to execute.

On real robot grasping, these models matched the blocking baseline's success rate while acting about
31–37% faster. **Main takeaway for us:** report how long the agent took to decide, and feed it back
as an input.

### 2.5 Stochastic execution delay (Valensi et al., ICLR 2024)

[Tree Search-Based Policy Optimization under Stochastic Execution Delay](https://arxiv.org/abs/2404.05440).
They show that once the delay values are observed, searching over Markov policies is enough. Their
model-based DEZ keeps queues of pending actions and their delays and predicts future states with
EfficientZero's model. **Main takeaway for us:** a world model can stand in for the augmentation,
in the spirit of Walsh's model-based simulation.

## 3. Systems that trained or acted live

| System | Game | Train or act live? | Decision rate | How time was handled |
|---|---|---|---|---|
| [GT Sophy](https://www.nature.com/articles/s41586-021-04357-7) (Sony AI, Nature 2022) | Gran Turismo Sport, PS4 | **trains live** | 10 Hz vs 60 Hz physics | asynchronous over HTTP; transitions with network delays filtered out; retrained with 100–250 ms added delay and stayed superhuman |
| [OpenAI Five](https://cdn.openai.com/dota-2.pdf) (2019) | Dota 2 | game and model run concurrently | 7.5 Hz (every 4th of 30 frames) | **action offset:** action at \(T+1\) comes from observation \(T\); 167–267 ms reaction time |
| [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) (Nature 2019) | StarCraft II | lockstep in training, live in evaluation | agent chooses when to observe next (mean 370 ms) | ~110 ms observation-to-action live; 22 actions per 5 s cap |
| [SIMA](https://arxiv.org/abs/2404.10179) (2024) | commercial 3D games | **acts live**; trained by imitation | 8-action sequences | trained on actions offset in time from the frames; matched buffering at evaluation |
| [SIMA 2](https://arxiv.org/abs/2512.04797) (2025) | commercial 3D games, Genie 3 | acts live | action chunks | Flash-Lite chosen for latency; slower Gemini Pro planner every \(k\) steps |
| [Lumine](https://arxiv.org/abs/2511.08892) (ByteDance, 2025) | Genshin Impact | acts live; trained by imitation | 5 Hz observations, 30 Hz actions | 6 chunks × 33 ms streamed as they decode; first chunk ~110 ms; thinks only when needed |
| [tmrl](https://github.com/trackmania-rl/tmrl) / [rtgym](https://github.com/yannbouteiller/rtgym) | TrackMania 2020 | **trains live** | 20 Hz | elastic clock; 2-action buffer in the observation; 4-frame history |
| [VPT](https://arxiv.org/abs/2206.11795) (OpenAI 2022) | Minecraft | trained on video | 20 Hz native interface | imitation on 70k hours of pseudo-labeled video; no live play needed for pretraining |
| [NitroGen](https://arxiv.org/abs/2601.02427) (NVIDIA 2026) | 1,000+ games | trained on video; evaluated frozen | 16-action chunks | imitation on 40k hours; evaluation pauses by intercepting the clock; "real-time ... deployment" left to future work |
| [OpenAI Universe](https://openai.com/index/universe/) (2016) | Flash, Atari via VNC | live | 5–60 FPS | ~100 ms VNC latency; deprecated; fragile under CPU spikes |

### 3.1 GT Sophy: the strongest proof that live training works

From the [Nature paper](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/nature22.pdf):

- **Setup.** "GT runs only on PlayStations … the agent runs on a separate computing device and
  communicates asynchronously with the game." Training used 10–20 PS4s, each controlling up to 20 cars.
- **Decision rate.** The agent ran at 10 Hz. "We tested action frequencies from 5 Hz to 60 Hz and found no
  substantial performance gains from acting more frequently than 10 Hz."
- **Delays.** "To reduce variance in time-sensitive rewards … we filtered transitions when network delays
  were encountered."
- **Robustness.** They "retrained our agent with delays of 100 ms, 200 ms and 250 ms … All three … achieved
  a superhuman lap time."
- **Cost.** More than 45,000 driving hours. The
  [Sony AI blog](https://ai.sony/blog/peeking-under-the-hood-of-gt-sophy) adds that hitting 10 Hz
  "99.9 percent of the time" took considerable engineering, and that they "had to adapt the algorithms to
  handle … missing observations or unexpected delays."

```mermaid
flowchart LR
    subgraph PS["PS4 × 10–20 (real time, 60 Hz)"]
        G["GT Sport<br/>up to 20 cars"]
    end
    subgraph RW["rollout workers"]
        A["policy copy<br/>acts at 10 Hz"]
    end
    T["trainer (GPU)<br/>QR-SAC"]
    B[("replay buffer")]
    G -- "latest state (HTTP)" --> A
    A -- "action per car" --> G
    A -- "(s, a, r, s') if not delayed" --> B
    B --> T
    T -- "new weights" --> A
```

```python
# GT Sophy-style asynchronous actor (pseudocode)
while True:
    t_tick = clock.next_tick(period=0.100)        # 10 Hz
    s = game.request_latest_state()               # don't wait for a 'step'
    a = policy(s)
    game.send(a)
    if game.ack_time(a) - t_tick > DELAY_BUDGET:  # network hiccup
        drop_transition()                         # keep timing-sensitive rewards clean
    else:
        replay.add(prev_s, prev_a, reward(prev_s, s), s)
    prev_s, prev_a = s, a
    maybe_pull_weights(policy)                    # learner updates asynchronously
```

### 3.2 OpenAI Five: pipeline the model behind the game

From [Appendix L](https://cdn.openai.com/dota-2.pdf): "rather than making the game engine wait for the
model to produce an action at time \(T\), we let the game engine carry on running until it produces an
observation at time \(T+1\) … the action which the model takes at time \(T+1\) is based upon the
observation at time \(T\)." That costs one step of reaction time and saves a large amount of compute,
because neither computation blocks the other. The action space also includes a "delay" field, 0–3, that
picks which frame inside the frameskip window the action lands on. The paper notes the model learned
not to use it.

```mermaid
sequenceDiagram
    participant G as Game (30 fps)
    participant M as Model
    G->>M: obs T (frames 0–3)
    Note over G: keeps running frames 4–7
    M-->>G: action from obs T
    G->>M: obs T+1 (frames 4–7)
    Note over G,M: action applied at T+1 was computed from obs T,<br/>a fixed one-step delay the policy learns around
    M-->>G: action from obs T+1
```

The trick: if the delay is constant and known, it is an RTMDP with \(d = 1\). Training and deployment use
the same pipeline, so there is no mismatch.

### 3.3 AlphaStar: lockstep training, modeled delays

AlphaStar trained through the lockstep SC2 API but imposed human-like limits. The Nature paper says the
~110 ms delay is "in real-time evaluation (not training)". The agent also "decide[s] ahead of time when to
observe next (on average 370 ms, but possibly multiple seconds)", and a monitoring layer caps it at 22
non-duplicate actions per 5 s. **Lesson:** you can train with clock control and still deploy live, if the
policy's own timing is part of its action space and the evaluation delay is small and roughly constant.

### 3.4 SIMA and SIMA 2: shift the labels, mirror the buffering

[SIMA](https://arxiv.org/abs/2404.10179), section 3.4.1:
- **Why latency matters.** The environments "do not stop and wait while the agent computes its next
  action".
- **The fix.** "We account for this latency during behavioral cloning by predicting actions that are offset
  in time relative to the visual input to the agent, and mirror this offset during evaluation by
  appropriate buffering of observations and actions."
- **Action rate.** The policy outputs "sequences of 8 actions".

[SIMA 2](https://arxiv.org/abs/2512.04797) adds two latency choices:
- it is fine-tuned from Gemini Flash-Lite "due to the latency constraints that come with embodied action";
- a slower Gemini Pro "operates at a slower cadence, reasoning over the recent video history every \(k\)
  steps".

```python
# SIMA-style delay-matched behavioral cloning
def make_bc_examples(video, actions, delay_frames):
    for t in range(len(video) - delay_frames):
        obs = video[t]
        target = actions[t + delay_frames : t + delay_frames + 8]  # 8-action chunk, shifted
        yield obs, target
# At evaluation: buffer so the chunk starts delay_frames after the frame it was computed from.
```

This is the cheapest fix of all. No new RL algorithm is needed, only shifted labels and a buffer at
evaluation that matches them.

### 3.5 Lumine: slow perception, fast streamed actions

[Lumine](https://arxiv.org/abs/2511.08892) (Qwen2-VL-7B) plays Genshin Impact live:
- It takes in pixels at 5 Hz and emits 6 chunks of 33 ms each, which is 30 Hz control.
- "Once a complete chunk is produced … it can be executed immediately without waiting for the full sequence
  to finish."
- After a 25.3× latency reduction, the first chunk arrives in about 110 ms, under the 200 ms budget.
- The paper is honest about what's left: the model "perceives visual inputs that are roughly 200 ms old".
  Reasoning steps can also go over budget and cause brief idle periods; it reasons only when needed.

### 3.6 tmrl and rtgym: an off-the-shelf real-time Gym clock

[rtgym](https://github.com/yannbouteiller/rtgym) comes from the authors of the random-delays paper and
drives [tmrl](https://github.com/trackmania-rl/tmrl), which trains TrackMania 2020 agents live. It is the
closest existing tool to what VidyaGym needs:

- **Elastic time steps.** "Time-steps are being elastically constrained to their nominal duration. When this
  elastic constraint cannot be satisfied, the previous time-step times out and the new time-step starts from
  the current timestamp."
- **Configuration.** `time_step_duration`, `start_obs_capture`, `time_step_timeout_factor` and
  `act_buf_len`. TrackMania uses 0.05 s steps (20 Hz), captures the observation 0.04 s into the step, and
  keeps a 2-action buffer.
- **Why 2 actions.** The maintainer
  [explains](https://github.com/trackmania-rl/tmrl/discussions/35) that the delay is "1 timestep, which is
  the duration of a forward pass … (+ 1 additional timestep accounting for the fact that observation
  capture is not instantaneous)".
- **`wait()`** pauses the clock between episodes.

```python
# rtgym elastic clock, simplified
def step(self, action):
    self.iface.send_control(action)              # applied immediately, held until replaced
    self.act_buf.append(action)                  # becomes part of the next observation
    self._sleep_until(self.t_start + self.obs_capture)
    obs, rew, term, info = self.iface.get_obs_rew_terminated_info()
    self._sleep_until(self.t_start + self.period)
    late = now() - (self.t_start + self.period)
    if late > self.timeout_factor * self.period:
        warn("time-step timed out")              # inference was too slow
        self.t_start = now()                     # restart the clock instead of drifting
    else:
        self.t_start += self.period              # absorb jitter: next step gets shorter
    return (obs, tuple(self.act_buf)), rew, term, False, info
```

```text
nominal:    |----- 50 ms -----|----- 50 ms -----|----- 50 ms -----|
actual:     |----- 50 ---|obs |------ 68 (slow) ------|-- 32 --|obs|
                                        ↑ stretched          ↑ shrunk to stay on schedule
timeout:    if a step overruns by more than timeout_factor × period, the schedule resets.
```

### 3.7 Learning from video sidesteps the clock for pretraining

[VPT](https://arxiv.org/abs/2206.11795) and [NitroGen](https://arxiv.org/abs/2601.02427) do most of their
learning offline. They label video with an inverse dynamics model (VPT) or from on-screen input overlays
(NitroGen), then run behavioral cloning. No live game is involved, so time control doesn't matter for that
phase. Humans' own reaction delay is baked into the labels, which is exactly the delay a live agent will
have. NitroGen still pauses the game for *evaluation*. Its appendix checks that "pausing and resuming the
game with random pause durations at high frequency" doesn't change replayed trajectories.

### 3.8 OpenAI Universe: what goes wrong without discipline

[Universe](https://openai.com/index/universe/) ran everything live over VNC:
- **Latency.** About 100 ms end to end; 20 ms observation lag and 10 ms action lag on a local network;
  80 ms and 30 ms over the internet.
- **Real-time semantics.** Its [docs](https://github.com/openai/universe/blob/master/doc/env_semantics.rst)
  warn that an agent "cannot take 'thinking breaks'".
- **Fragility.** A [post-mortem](https://blog.aqnichol.com/2017/06/11/why-im-remaking-openai-universe/)
  names the core problem: "any hiccups on your training machine (e.g. a CPU spike …) might suddenly change
  the frame rate at which your AI experiences its virtual environment."

It was deprecated. The gap between it and GT Sophy is a fixed, monitored decision rate and filtering out
the transitions that miss it.

## 4. Tricks that make real time work

| Trick | What it fixes | Source | Cost |
|---|---|---|---|
| Fixed decision rate well below the frame rate | gives inference a budget; easier credit assignment | GT Sophy 10 Hz, OpenAI Five 7.5 Hz, tmrl 20 Hz | coarser control (GT Sophy found no gain above 10 Hz) |
| Action buffer or previous action in the observation | restores the Markov property under delay | Katsikopoulos 2003, RTMDP, rtgym `act_buf_len` | input grows with the delay |
| Elapsed time or delay in the observation | handles variable inference time | Xiao 2020 (\(t_{AS}\)), RDMDP (\(\omega, \alpha\)) | needs accurate timestamps |
| Fixed pipeline offset | turns jittery delay into a constant one-step delay | OpenAI Five | +1 step of reaction time |
| Delay-shifted imitation labels | matches imitation data to deployment | SIMA | the delay must be stable |
| Delay randomization in training | robustness to jitter and a slower host | Tan 2018 (0–40 ms per episode), GT Sophy 100–250 ms | slightly worse peak performance |
| Action chunks with streamed execution | hides slow inference | SIMA, Lumine, NitroGen, ACT | open-loop inside a chunk |
| Chunks conditioned on the committed prefix | no jerk at chunk boundaries | [RTC](https://arxiv.org/abs/2506.07339), [training-time RTC](https://arxiv.org/abs/2512.05964) | model change or inference overhead |
| Slow/fast hierarchy | puts big reasoning models in real-time loops | SIMA 2 + Gemini Pro, Lumine's occasional thinking, TORSI | two models |
| Asynchronous actor and learner | learning updates don't stall acting | GT Sophy, Yuan and Mahmood 2022 | stale policies (off-policy correction) |
| Drop transitions that missed the deadline | clean, time-sensitive rewards | GT Sophy | lost data |
| Many parallel instances | throughput | GT Sophy (20 cars × 20 PS4s) | hardware |
| Sticky actions or random frame skip | robustness to timing noise in deterministic games | [Machado et al. 2018](https://jair.org/index.php/jair/article/view/11182) | artificial noise |

### 4.1 Action chunking under latency (RTC)

Physical Intelligence's [Real-Time Chunking](https://arxiv.org/abs/2506.07339) (NeurIPS 2025) poses the
next chunk as inpainting:
- The first \(d\) actions, which run while the model is still thinking, are frozen to the old chunk.
- The overlapping actions after them are softly guided, with weights decaying from 1 to 0.
- Only the tail is generated freely.

It stays robust with 100–200 ms of injected latency, and some tasks succeed with more than 300 ms. The
follow-up [training-time RTC](https://arxiv.org/abs/2512.05964) gets the same result by "simulating
inference delay at training time and conditioning on action prefixes directly". It samples delays
uniformly from 0 to 10 steps during training.

```text
chunk k   :  a0  a1  a2  a3  a4  a5  a6  a7          (H = 8)
inference :  |--- d = 3 steps ---|
chunk k+1 :              [a3  a4  a5] a6' a7' a8' a9' a10'
                          frozen      soft  →   free
                          (will run   guidance  (new plan)
                           anyway)
```

```python
# training-time RTC: teach the model to continue a committed prefix
def rtc_training_example(obs, chunk, max_delay=10):
    d = random.randint(0, max_delay)            # simulated inference delay
    prefix = chunk[:d]                          # actions already committed live
    return dict(obs=obs, prefix=prefix), chunk[d:]
# at runtime: prefix = the actions the executor will run while this call is in flight
```

### 4.2 Slow teacher, fast student (RealtimeBench and TORSI)

[The World Won't Wait](https://arxiv.org/abs/2610.20665) (RealtimeBench) runs 180 tasks across six game
types under a paused clock, a live clock, and live clocks sped up 1.5× and 2×. The ranking flips:
- GPT-6.1-sol, at about 19 s per response, beats the faster Jev in 5 of 6 game types when paused.
- Under the live clock it averages 1.51 against Jev's 13.51.

TORSI fixes this by moving the slow model offline. A slow teacher studies the fast student's failures,
*tests corrections in paused games*, and writes instructions the student follows live. Two rounds raise
Jev from 13.51 to 24.19.

```mermaid
xychart-beta
    title "RealtimeBench, live clock: mean score (0–100)"
    x-axis ["GPT-6.1-sol (slow)", "Jev (fast)", "Jev + TORSI"]
    y-axis "score" 0 --> 30
    bar [1.51, 13.51, 24.19]
```

Two lessons apply to us:
1. A paused score does not predict a live score.
2. Even this real-time paper uses pausing, for offline practice. Similarly,
   [GameWorld](https://arxiv.org/abs/2604.07429) reports its real-time variant, GameWorld-RT, separately
   and says the two "should not be compared directly". [VideoGameBench](https://arxiv.org/abs/2505.18134)
   ships a paused "Lite" variant to separate reasoning from reaction time.

### 4.3 World models: learn the policy off the clock

[DreamerV3](https://arxiv.org/abs/2301.04104) and [DIAMOND](https://arxiv.org/abs/2405.12399) train the
policy inside a learned model. The real environment is used only for data collection, so most of the
learning is free of the clock. DreamerV3 collected Minecraft diamonds from scratch; DIAMOND reached a
1.46 mean human-normalized score on Atari 100k. For live games this is a strong route:
1. Collect real-time data at 1×.
2. Train the model, then the policy, at any speed.
3. Deploy at the same decision rate as the collected data.

## 5. What real time costs

```mermaid
flowchart TD
    Q1{"Can the agent decide within<br/>one decision period (≤100–200 ms)?"}
    Q2{"Do you need faster than 1× real time<br/>per game copy, or exact replay?"}
    Q3{"Is the eval comparing agents<br/>with very different latency?"}
    LIVE["Real-time mode<br/>(delay-aware observation, elastic clock)"]
    FREEZE["Freeze agent<br/>(exact delayed MDP, faster than real time)"]
    BOTH["Report both: paused and live"]
    HIER["Slow/fast hierarchy or<br/>offline teacher (TORSI)"]
    Q1 -- yes --> Q2
    Q1 -- no --> HIER --> Q2
    Q2 -- no --> Q3
    Q2 -- yes --> FREEZE
    Q3 -- no --> LIVE
    Q3 -- yes --> BOTH
```

For reference, the comparison that led to dropping freezing:

| | Real time | Freeze (removed) |
|---|---|---|
| Works on any game | **yes**, needs no injection | needs the hook agent per graphics API |
| Throughput per game copy | capped at 1× (e.g. 10 decisions/s) | measured ~7× real time on Teeworlds (103 steps/s × 4 frames at 60 fps) |
| Reproducible episodes | no | yes, given a deterministic game |
| Slow (LLM) agents | fails unless hierarchical | fine |
| Matches deployment | **by construction** | only if the delay is simulated |
| Engineering risk | timing jitter, host load | hook coverage, game-specific waits |

With a freeze agent, a delayed MDP could be simulated exactly. You'd apply \(a_{t-1}\) for \(d\) frames,
then \(a_t\), at whatever speed the host allows. That is the one thing real time can't do: without freezing,
the delay can only be measured. VidyaGym gives that up in exchange for working on every game unmodified.
Where 1× throughput is the bottleneck, a world model trained on live data (D4) is the alternative.

```python
# With a freeze agent: emulate live deployment exactly, at more than real-time speed
def delayed_step(game, a_new, state, d_frames, period):
    game.advance(d_frames, action=state.prev)          # world moves while "thinking"
    game.advance(period - d_frames, action=a_new)      # new action lands late
    state.prev = a_new
    return game.frame(), state
# Sample d_frames per episode from the measured live delay histogram (Tan et al. 2018 style).
```

## 6. Proposal for VidyaGym

### 6.1 Real-time stepping mode

Real time is the only stepping mode. The bridge doesn't control time; the environment owns an
`rtgym`-style clock. This section is the first sketch. The configuration that was adopted,
`make(timing=Timing(...))`, is in [REAL_TIME_STEPPING.md](REAL_TIME_STEPPING.md).

```yaml
# vidyagym.yaml (first sketch, superseded)
step:
  decision_hz: 10           # GT Sophy 10, OpenAI Five 7.5, tmrl 20
  obs_capture_offset: 0.8   # capture at 80% of the period, as in rtgym start_obs_capture
  timeout_factor: 1.0       # elastic stretch before a step is declared late
  action_buffer: 2          # pending actions included in the observation
  frame_history: 4          # tmrl uses 4
  drop_late_transitions: true
```

```python
class RealtimeEnv(gym.Env):
    def reset(self, seed=None):
        self.game.reset_task()
        self.buf = deque([NOOP] * K, maxlen=K)
        self.t_next = now() + self.period
        f = self.game.latest_frame()                   # (pixels, frame_index, capture_time)
        self.last_f = f
        return self._obs(f), {}

    def step(self, action):
        t_decided = now()
        self.game.send(action)                         # held until the next send
        t_applied = self.game.input_ack_time()
        self.buf.append(action)

        sleep_until(self.t_next - self.period * (1 - self.capture_offset))
        f = self.game.latest_frame()
        events = self.game.events(self.last_f.index, f.index)  # timestamped by the game
        reward = self.task.reward(events)

        sleep_until(self.t_next)
        late = now() - self.t_next > self.timeout_factor * self.period
        self.t_next = (now() if late else self.t_next) + self.period

        info = dict(
            frame=f.index, capture_time=f.time,
            decide_ms=1e3 * (t_decided - self.last_f.time),   # agent think time (Xiao t_AS)
            apply_ms=1e3 * (t_applied - t_decided),           # action delay (RDMDP α)
            late=late,                                        # GT Sophy: drop these
        )
        self.last_f = f
        return self._obs(f), reward, self.task.done(events), False, info

    def _obs(self, f):
        return dict(pixels=self.history.push(f.pixels),
                    pending=np.stack(self.buf),               # RTMDP / rtgym action buffer
                    delay=self.delay_estimate())              # RDMDP ω, α
```

Things this standardizes, each traceable to a paper above:

1. **Rewards from timestamped events, not frame diffs.** Events get attributed to the interval in which an
   action was applied. GT Sophy filtered rewards when delays hit; we can attribute them exactly instead.
2. **Every step logs its delays.** `decide_ms`, `apply_ms` and `late` go into the trace, so delay-correcting
   algorithms such as DCAC can use them, and qualification can check them.
3. **Late steps are flagged, not hidden.** Trainers can drop them, as GT Sophy did, or keep them.
4. **The same wrapper serves training and evaluation.** No mismatch by construction.

### 6.2 Training recipes we document, in order of cost

1. **Imitation from recordings with delay-shifted labels** (SIMA, VPT, NitroGen). Record live play
   through the same wrapper, so the labels already carry the deployment delay.
2. **Online RL with the delay-aware observation** (RTMDP, tmrl, GT Sophy). Use many instances and an
   asynchronous learner.
3. **Action-chunk policies conditioned on the committed prefix** (training-time RTC) for large models.
4. **A slow/fast hierarchy** (SIMA 2, Lumine, TORSI) for language-model agents.
5. **A world model trained from live data** (DreamerV3, DIAMOND) when 1× throughput is the bottleneck.

### 6.3 Qualification checks (additions to `vidyagym qualify`)

| Check | Pass criterion | Why |
|---|---|---|
| Decision-rate jitter | at least 99% of steps within `timeout_factor` (GT Sophy reached 99.9% at 10 Hz) | Universe failure mode |
| Delay histogram recorded | p50 and p99 of `decide_ms` and `apply_ms` in `EVIDENCE.md` | needed for delay randomization |
| Train and evaluation delay match | evaluation p50 inside the training delay range | the distribution-match requirement |
| Late-step rate under load | below 1% with N parallel instances on target hardware | host contention on Modal |
### 6.4 What happened to the freeze agent

It was removed. It needed a hook library per OS and graphics API, and it assumed the game reads
time through calls we can intercept. VidyaGym doesn't make either assumption. Slow agents are
handled by the slow/fast split (E1–E2), and fair comparison across hosts by measured timing
limits (see [REAL_TIME_STEPPING.md](REAL_TIME_STEPPING.md)).

## References

Theory:
- Katsikopoulos, K. V., and Engelbrecht, S. E. (2003). Markov decision processes with delays and
  asynchronous cost collection. *IEEE TAC* 48(4). [doi](https://doi.org/10.1109/tac.2003.809799)
- Walsh, T. J., Nouri, A., Li, L., and Littman, M. L. (2009). Learning and planning in environments with
  delayed feedback. *JAAMAS*. [pdf](https://thomasjwalsh.net/pub/jaamas09Delayed.pdf)
- Ramstedt, S., and Pal, C. (2019). Real-Time Reinforcement Learning. *NeurIPS*.
  [arXiv:1911.04448](https://arxiv.org/abs/1911.04448)
- Bouteiller, Y., Ramstedt, S., Beltrame, G., Pal, C., and Binas, J. (2021). Reinforcement Learning with
  Random Delays. *ICLR*. [arXiv:2010.02966](https://arxiv.org/abs/2010.02966)
- Xiao, T., Jang, E., Kalashnikov, D., Levine, S., Ibarz, J., Hausman, K., and Herzog, A. (2020). Thinking
  While Moving: Deep RL with Concurrent Control. *ICLR*. [arXiv:2004.06089](https://arxiv.org/abs/2004.06089)
- Valensi, D., Derman, E., Mannor, S., and Dalal, G. (2024). Tree Search-Based Policy Optimization under
  Stochastic Execution Delay. *ICLR*. [arXiv:2404.05440](https://arxiv.org/abs/2404.05440)

Real-time systems in games:
- Wurman, P. R., et al. (2022). Outracing champion Gran Turismo drivers with deep reinforcement learning.
  *Nature* 602. [link](https://www.nature.com/articles/s41586-021-04357-7)
- Berner, C., et al. (2019). Dota 2 with Large Scale Deep Reinforcement Learning.
  [arXiv:1912.06680](https://arxiv.org/abs/1912.06680)
- Vinyals, O., et al. (2019). Grandmaster level in StarCraft II using multi-agent reinforcement learning.
  *Nature* 575. [link](https://www.nature.com/articles/s41586-019-1724-z)
- SIMA Team (2024). Scaling Instructable Agents Across Many Simulated Worlds.
  [arXiv:2404.10179](https://arxiv.org/abs/2404.10179)
- SIMA Team (2025). SIMA 2: A Generalist Embodied Agent for Virtual Worlds.
  [arXiv:2512.04797](https://arxiv.org/abs/2512.04797)
- Lumine (ByteDance Seed, 2025). An Open Recipe for Building Generalist Agents in 3D Open Worlds.
  [arXiv:2511.08892](https://arxiv.org/abs/2511.08892)
- Bouteiller, Y., et al. `rtgym` and `tmrl`. [rtgym](https://github.com/yannbouteiller/rtgym),
  [tmrl](https://github.com/trackmania-rl/tmrl)
- Baker, B., et al. (2022). Video PreTraining (VPT). [arXiv:2206.11795](https://arxiv.org/abs/2206.11795)
- Magne, L., et al. (2026). NitroGen: An Open Foundation Model for Generalist Gaming Agents.
  [arXiv:2601.02427](https://arxiv.org/abs/2601.02427)
- OpenAI (2016). Universe. [blog](https://openai.com/index/universe/),
  [env semantics](https://github.com/openai/universe/blob/master/doc/env_semantics.rst)
- Machado, M. C., et al. (2018). Revisiting the Arcade Learning Environment. *JAIR* 61.
  [link](https://jair.org/index.php/jair/article/view/11182)

Robotics timing (the same problem, studied more carefully):
- Mahmood, A. R., Korenkevych, D., Komer, B. J., and Bergstra, J. (2018). Setting up a Reinforcement
  Learning Task with a Real-World Robot. *IROS*. [arXiv:1803.07067](https://arxiv.org/abs/1803.07067).
  A random action-update delay with an 80 ms mean "caused significant deterioration"; a 2 ms mean actuation
  delay "devastated learning completely".
- Yuan, Y., and Mahmood, A. R. (2022). Asynchronous Reinforcement Learning for Real-Time Control of Physical
  Robots. *ICRA*. [arXiv:2203.12759](https://arxiv.org/abs/2203.12759)
- Tan, J., et al. (2018). Sim-to-Real: Learning Agile Locomotion For Quadruped Robots. *RSS*.
  [arXiv:1804.10332](https://arxiv.org/abs/1804.10332)
- Black, K., Galliker, M. Y., and Levine, S. (2025). Real-Time Execution of Action Chunking Flow Policies.
  *NeurIPS*. [arXiv:2506.07339](https://arxiv.org/abs/2506.07339)
- Training-Time Action Conditioning for Efficient Real-Time Chunking (2025).
  [arXiv:2512.05964](https://arxiv.org/abs/2512.05964)
- Zhao, T. Z., Kumar, V., Levine, S., and Finn, C. (2023). Learning Fine-Grained Bimanual Manipulation with
  Low-Cost Hardware (ACT). *RSS*. [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)

Evaluation and world models:
- The World Won't Wait: Evaluating and Teaching Agents Under a Live Clock (RealtimeBench, TORSI) (2026).
  [arXiv:2610.20665](https://arxiv.org/abs/2610.20665)
- GameWorld: Towards Standardized and Verifiable Evaluation of Multimodal Game Agents (2026).
  [arXiv:2604.07429](https://arxiv.org/abs/2604.07429)
- VideoGameBench (2025). [arXiv:2505.18134](https://arxiv.org/abs/2505.18134)
- Hafner, D., et al. (2023/2025). Mastering Diverse Domains through World Models (DreamerV3).
  [arXiv:2301.04104](https://arxiv.org/abs/2301.04104)
- Alonso, E., et al. (2024). Diffusion for World Modeling: Visual Details Matter in Atari (DIAMOND).
  *NeurIPS*. [arXiv:2405.12399](https://arxiv.org/abs/2405.12399)
