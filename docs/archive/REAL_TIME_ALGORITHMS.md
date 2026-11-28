# Real-time algorithms catalog: pseudocode for every method

Companion to [REAL_TIME_RESEARCH.md](REAL_TIME_RESEARCH.md). That document explains *why*. This one gives
every algorithm it cites as pseudocode, with its paper and the equation it implements. Each entry also
says what the environment must expose for the method to work, because that is what VidyaGym has to
provide.

The pseudocode is Python-like and is written from the papers' definitions. Where a paper gives an explicit
algorithm, the pseudocode follows it line for line and says so. Where a paper describes a method only in
prose, the entry is marked **sketch**.

## Notation

| Symbol | Meaning |
|---|---|
| \(s_t, o_t\) | true state, observation at decision step \(t\) |
| \(a_t\) | action chosen at step \(t\) |
| \(d\) | delay in decision steps (observation + inference + actuation) |
| \(u_t\) | buffer of actions sent but not yet visible in an observation |
| \(\omega_t, \alpha_t\) | observation delay, action delay (Bouteiller et al.) |
| \(t_{AS}\) | action-selection time: capture + inference + communication (Xiao et al.) |
| \(H, s\) | chunk prediction horizon, execution horizon (Black et al.) |
| \(\gamma, \alpha\) | discount, entropy temperature |

## Map

```mermaid
flowchart TB
    subgraph F["A. Formulations (environment wrappers)"]
        A1["A1 Delay augmentation<br/>Katsikopoulos 2003"]
        A2["A2 Model-based simulation<br/>Walsh 2009"]
        A3["A3 RTMDP<br/>Ramstedt 2019"]
        A4["A4 Random-delay MDP<br/>Bouteiller 2021"]
        A5["A5 Sticky actions<br/>Machado 2018"]
        A6["A6 Latency model + randomization<br/>Tan 2018"]
    end
    subgraph L["B. Learning algorithms"]
        B1["B1 RTAC"]
        B2["B2 DCAC"]
        B3["B3 Concurrent Q (VTG)<br/>Xiao 2020"]
        B4["B4 DEZ<br/>Valensi 2024"]
        B5["B5 QR-SAC<br/>GT Sophy 2022"]
        B6["B6 Async actor/learner<br/>Yuan 2022"]
    end
    subgraph X["C. Execution schemes"]
        C1["C1 rtgym elastic clock"]
        C2["C2 Action offset<br/>OpenAI Five"]
        C3["C3 Self-timed obs + APM cap<br/>AlphaStar"]
        C4["C4 Temporal ensembling<br/>ACT 2023"]
        C5["C5 Real-time chunking<br/>Black 2025"]
        C6["C6 Training-time RTC"]
        C7["C7 Streamed chunks + hybrid thinking<br/>Lumine"]
    end
    subgraph D["D. Learning from data"]
        D1["D1 Delay-shifted BC<br/>SIMA"]
        D2["D2 IDM pseudo-labels<br/>VPT"]
        D3["D3 Flow-matching chunk BC<br/>NitroGen"]
        D4["D4 World model + imagination<br/>DIAMOND / Dreamer"]
    end
    subgraph E["E. Slow/fast systems"]
        E1["E1 Planner every k steps<br/>SIMA 2"]
        E2["E2 TORSI<br/>RealtimeBench"]
    end
    A3 --> B1
    A4 --> B2
    A1 --> A2 --> B4
    A3 --> B3
    C4 --> C5 --> C6
    D3 --> C5
    C1 --> B6
```

---

## A. Formulations

### A1. Delay augmentation (Katsikopoulos and Engelbrecht, 2003)

**Paper:** Markov decision processes with delays and asynchronous cost collection, *IEEE TAC* 48(4).
[doi](https://doi.org/10.1109/tac.2003.809799)

**Equation:** with constant delay \(d\), the delayed problem is an MDP over
\(x_t = (o_{t-d}, a_{t-d}, \dots, a_{t-1}) \in S \times A^d\).

```python
class DelayAugmented(gym.Wrapper):
    """Constant observation delay d becomes a Markov problem: state = stale obs + pending actions."""
    def __init__(self, env, d, noop):
        super().__init__(env)
        self.d, self.noop = d, noop

    def reset(self):
        o = self.env.reset()
        self.obs_q = deque([o] * (self.d + 1), maxlen=self.d + 1)   # obs pipeline
        self.pending = deque([self.noop] * self.d, maxlen=self.d)   # u_t
        return self._x()

    def step(self, a):
        o, r, done, info = self.env.step(a)       # action applies now; we see the effect d steps late
        self.obs_q.append(o)
        self.pending.append(a)
        return self._x(), r, done, info           # rewards may also be delayed; K&E show it's equivalent

    def _x(self):
        return (self.obs_q[0], tuple(self.pending))   # (o_{t-d}, a_{t-d..t-1})
```

**Environment must expose:** a constant, known \(d\), or the means to make it constant.

### A2. Model-based simulation, MBS (Walsh, Nouri, Li and Littman, 2009)

**Paper:** Learning and planning in environments with delayed feedback, *JAAMAS*.
[pdf](https://thomasjwalsh.net/pub/jaamas09Delayed.pdf)

**Idea:** instead of learning over the exponentially large \(S \times A^d\), learn a model of the
undelayed environment. Roll the pending actions through it to estimate the current state, then act with
an undelayed policy. Works in deterministic or "benignly stochastic" environments.

```python
def mbs_act(model, policy, o_stale, pending):
    s_hat = o_stale
    for a in pending:                 # simulate what happened since the observation was taken
        s_hat = model.predict(s_hat, a)
    return policy(s_hat)              # policy trained on the ordinary, undelayed MDP

def mbs_train(env, d):
    model, policy = Model(), Policy()
    for transition in collect(env):   # delayed tuples re-aligned to (s, a, s') using known d
        model.fit(transition)
    policy = plan_or_rl(model)        # undelayed problem
    return model, policy
```

**Environment must expose:** \(d\) and data that can be re-aligned to undelayed transitions, for example a
game-frame index on every observation and every applied action.

### A3. Real-time MDP, RTMDP (Ramstedt and Pal, NeurIPS 2019)

**Paper:** Real-Time Reinforcement Learning. [arXiv:1911.04448](https://arxiv.org/abs/1911.04448),
[code](https://github.com/rmst/rtrl)

**Definition:** the agent has exactly one step to choose. The augmented state is \(x_t = (s_t, a_{t-1})\).
The environment transitions under the *previous* action, and the reward is \(r(s_t, a_{t-1})\).

```python
class RTMDP(gym.Wrapper):
    def reset(self):
        s = self.env.reset()
        self.a_prev = self.noop
        return (s, self.a_prev)

    def step(self, a):
        s_next, r, done, info = self.env.step(self.a_prev)   # world advances under a_{t-1}
        self.a_prev = a                                      # a_t takes effect next step
        return (s_next, a), r, done, info
```

```text
turn-based:   s0 --a0--> s1 --a1--> s2            (a_t acts on s_t)
real-time :   s0 --a₋₁--> s1 --a0--> s2 --a1-->   (a_t chosen during s_t, acts on s_{t+1})
```

**Environment must expose:** a fixed decision period. A live game on an elastic clock approximates this
when inference takes one step.

### A4. Random-delay MDP, RDMDP (Bouteiller, Ramstedt, Beltrame, Pal and Binas, ICLR 2021)

**Paper:** Reinforcement Learning with Random Delays. [arXiv:2010.02966](https://arxiv.org/abs/2010.02966),
[code](https://github.com/rmst/rlrd)

**Definition:** \(x_t = (s_t, u_t, \omega_t, \alpha_t)\), where \(s_t\) is the delayed observation, \(u_t\)
the last \(K\) actions sent, \(\omega_t\) the observation delay and \(\alpha_t\) the action delay. The
observation delay grows by at most one per step. With constant delays this reduces to Walsh's constantly
delayed MDP.

```python
class RandomDelayEnv(gym.Wrapper):
    """Simulates RDMDP dynamics on top of a step-able env (e.g. a frozen game)."""
    def __init__(self, env, K, sample_obs_delay, sample_act_delay, noop):
        super().__init__(env)
        self.K, self.p_omega, self.p_alpha, self.noop = K, sample_obs_delay, sample_act_delay, noop

    def reset(self):
        s = self.env.reset()
        self.u = deque([self.noop] * self.K, maxlen=self.K)
        self.hist = [s]                          # true states, indexed by step
        self.t, self.omega, self.alpha = 0, 0, 0
        return (s, tuple(self.u), 0, 0)

    def step(self, a):
        self.u.appendleft(a)                     # u[0] is the newest action
        self.alpha = self.p_alpha()              # which buffered action reaches the game now
        applied = self.u[min(self.alpha, self.K - 1)]
        s, r, done, info = self.env.step(applied)
        self.hist.append(s); self.t += 1
        self.omega = min(self.omega + 1, self.p_omega())   # delay grows by ≤ 1 per step
        s_seen = self.hist[self.t - self.omega]
        return (s_seen, tuple(self.u), self.omega, self.alpha), r, done, info
```

**Environment must expose:** the per-step \(\omega\) and \(\alpha\). Live, that means timestamps on capture,
on action send and on action acknowledgement.

### A5. Sticky actions (Machado et al., JAIR 2018)

**Paper:** Revisiting the Arcade Learning Environment. [JAIR 61](https://jair.org/index.php/jair/article/view/11182)

**Definition:** at each emulator frame, the environment executes the agent's previous action with
probability \(\varsigma\) (0.25 in the protocol) instead of the new one. Recommended frame skip is 5.

```python
def sticky_step(emulator, a_new, state, stickiness=0.25, frameskip=5):
    total = 0.0
    for _ in range(frameskip):
        if random.random() >= stickiness:
            state.executed = a_new           # otherwise keep repeating the previous action
        total += emulator.act(state.executed)
    return emulator.screen(), total
```

**Environment must expose:** frame-level control. Live games provide this stochasticity "for free" through
timing jitter; this is how emulators and simulators that can step frames *imitate* real-time noise.
VidyaGym doesn't need it.

### A6. Latency model and latency randomization (Tan et al., RSS 2018)

**Paper:** Sim-to-Real: Learning Agile Locomotion For Quadruped Robots.
[arXiv:1804.10332](https://arxiv.org/abs/1804.10332)

**Method:**
- Keep a timestamped observation history. When the controller needs an observation, linearly interpolate
  the one from \(t - t_{latency}\).
- Measure real latency with a one-step command spike: 3 ms on the microcontroller, 15–19 ms on the TX2.
- Randomize latency per episode during training, from 0 to 40 ms.

```python
class LatencyObs:
    def __init__(self):
        self.hist = []                                   # [(time, obs)]

    def record(self, t, o):
        self.hist.append((t, o))

    def observe(self, t_now, latency):
        t_q = t_now - latency
        for (t0, o0), (t1, o1) in zip(self.hist, self.hist[1:]):
            if t0 <= t_q <= t1:
                w = (t_q - t0) / (t1 - t0)
                return (1 - w) * o0 + w * o1             # linear interpolation
        return self.hist[0][1]

def train_episode(sim, policy, lat=LatencyObs()):
    latency = random.uniform(0.0, 0.040)                 # domain randomization, per episode
    while not sim.done():
        lat.record(sim.time(), sim.raw_obs())
        sim.apply(policy(lat.observe(sim.time(), latency)))
        sim.advance(dt)
```

**Environment must expose:** a latency histogram measured on the deployment host, so the training range
covers it.

---

## B. Learning algorithms

### B1. Real-Time Actor-Critic, RTAC (Ramstedt and Pal, 2019)

**Equations:**
- Critic (Eq. 8 and 13): a state-value function over the augmented state, \(v(x_t)\) with
  \(x_t = (s_t, a_{t-1})\).
- Target: \(r(s_t, a_{t-1}) + \gamma\, \mathbb{E}_{a\sim\pi(\cdot\mid x_t)}[\bar v(s_{t+1}, a) - \alpha \log\pi(a\mid x_t)]\).
  The sampled transition \(s_t \to s_{t+1}\) is valid for *any* new action, so \(v\) can be learned
  off-policy without learning the "pass-through" dynamics.
- Actor (Eq. 10): \(\mathrm{KL}\big(\pi(\cdot\mid x_t)\,\|\,\exp(\tfrac{\gamma}{\alpha} v(s_{t+1},\cdot))/Z\big)\).
- Merged actor and critic (Eq. 14): \(L = \beta L_\pi + (1-\beta) L_v\). Two critics (min), target network.

```python
def rtac_update(batch, pi, v1, v2, v1_targ, v2_targ, alpha, gamma, beta, tau):
    x, r, s_next = batch.x, batch.r, batch.s_next          # x = (s_t, a_{t-1})
    a, logp = pi.rsample(x)                                # new action, reparameterized
    x_next = (s_next, a)                                   # next augmented state, known exactly

    with no_grad():
        v_targ = r + gamma * (1 - batch.done) * (
            torch.min(v1_targ(x_next), v2_targ(x_next)) - alpha * logp)
    loss_v = ((v1(x) - v_targ) ** 2).mean() + ((v2(x) - v_targ) ** 2).mean()

    # actor: maximize the value of the *next* augmented state the action creates
    loss_pi = (alpha * logp - gamma * torch.min(v1(x_next), v2(x_next))).mean()

    (beta * loss_pi + (1 - beta) * loss_v).backward()      # Eq. 14, merged network
    opt.step(); polyak(v1_targ, v1, tau); polyak(v2_targ, v2, tau)
```

**Environment must expose:** the RTMDP wrapper (A3), or a live game at a fixed rate that is one inference
step long.

### B2. Delay-Correcting Actor-Critic, DCAC (Bouteiller et al., 2021)

**Equations:**
- *Partial trajectory resampling* (Def. 3). Replace each buffered action that hasn't yet influenced any
  observation with a fresh sample from the current policy. Valid while \(\omega^*_t + \alpha^*_t \ge t\)
  (Theorem 1, Eq. 4).
- *n-step soft value target* (Def. 5) on the resampled sub-trajectory.
- *Critic loss* (Def. 6): \(\mathbb{E}\big[(v_\theta(x_0) - \hat v^{soft}_n(x_0; \tau^*_n))^2\big]\).
- *Actor loss* (Def. 7): \(-\mathbb{E}[\hat v^{soft}_n(x_0; \tau^*_n)]\), backpropagated through the
  resampled action buffers.

```python
def longest_valid(traj):
    """Largest n such that no observation in traj[1..n] depends on a resampled action."""
    n = 0
    for i, x in enumerate(traj[1:], start=1):
        if x.omega + x.alpha < i:      # total delay shorter than the distance: influence has arrived
            break
        n = i
    return n

def resample(x0, traj, pi):
    """Def. 3: recursively replace the newest action in each buffer with a ~ pi(.|x*_{i-1})."""
    out, prev = [], x0
    for x in traj:
        a = pi.rsample(prev)                         # differentiable sample
        u_new = (a,) + prev.u[:-1]                   # shift buffer, insert resampled action
        x_star = x.replace(u=u_new)                  # s, omega, alpha, r unchanged
        out.append(x_star)
        prev = x_star
    return out

def dcac_update(replay, pi, v, v_targ, alpha, gamma):
    x0, traj = replay.sample_subtrajectory()
    n = longest_valid([x0] + traj)
    tau = resample(x0, traj[:n], pi)

    def v_soft_n(x_start, tau):                      # Def. 5, entropy-augmented n-step target
        ret, disc, prev = 0.0, 1.0, x_start
        for x in tau:
            ret += disc * (x.r - alpha * pi.logp(x.u[0], prev))
            disc *= gamma
            prev = x
        return ret + disc * v_targ(prev)

    loss_v = (v(x0) - v_soft_n(x0, detach(tau))) ** 2  # Def. 6
    loss_pi = -v_soft_n(x0, tau)                       # Def. 7: gradient flows through resampled u
    step(loss_v, loss_pi)
```

**Environment must expose:** \(\omega\) and \(\alpha\) on every logged step. Without them, \(n\) can't be
computed.

### B3. Concurrent Q-learning with concurrent knowledge (Xiao et al., ICLR 2020)

**Paper:** Thinking While Moving. [arXiv:2004.06089](https://arxiv.org/abs/2004.06089)

**Equation (discrete time):** the Q-function is conditioned on the previous action and the selection
time:

\[
Q(s_t, a_{t-1}, a_t, t, t_{AS}, H) = r(s_t, a_{t-1}) + \gamma^{t_{AS}/H}\,\mathbb{E}\, Q(s_{t+t_{AS}}, a_t, a_{t+1}, \dots)
\]

The concurrent Bellman operator stays a contraction. Their practical features are:
- the previous action \(a_{t-1}\);
- the action-selection time \(t_{AS}\);
- **vector-to-go (VTG)**, the part of the previous action left to execute when the state is measured.

```python
def concurrent_features(s, a_prev, t_as, vtg):
    return concat(s, a_prev, [t_as], vtg)            # any subset suffices in theory; VTG works best on robots

def concurrent_q_target(batch, Q_targ, gamma, H):
    x_next = concurrent_features(batch.s_next, batch.a, batch.t_as_next, batch.vtg_next)
    a_star = argmax_a(Q_targ, x_next)                # QT-Opt-style CEM in the paper's grasping setup
    discount = gamma ** (batch.t_as / H)             # fractional step: time passed while thinking
    return batch.r + discount * Q_targ(x_next, a_star)

def update(batch, Q, Q_targ):
    x = concurrent_features(batch.s, batch.a_prev, batch.t_as, batch.vtg)
    loss = (Q(x, batch.a) - concurrent_q_target(batch, Q_targ, gamma, H)) ** 2
    step(loss)
```

**Environment must expose:** \(t_{AS}\) per step (`decide_ms` in VidyaGym's proposed `info`), and the held
action, from which VTG can be computed for held keys or stick positions.

### B4. Delayed EfficientZero, DEZ (Valensi, Derman, Mannor and Dalal, ICLR 2024) — sketch

**Paper:** Tree Search-Based Policy Optimization under Stochastic Execution Delay.
[arXiv:2404.05440](https://arxiv.org/abs/2404.05440)

**Result:** with observed delay values, Markov policies suffice; no history-dependent policy is needed.
DEZ keeps two queues, the pending actions and their delays, predicts the state at which the new action
will execute with EfficientZero's learned dynamics, and runs MCTS from there.

```python
def dez_act(net, obs, pending, delays, now):
    z = net.represent(obs)
    # roll the latent forward through every action that will execute before ours does
    for a, t_exec in sorted(zip(pending, delays), key=lambda p: p[1]):
        if t_exec <= now + delays[-1]:
            z = net.dynamics(z, a)
    root = mcts(net, z)                     # standard EfficientZero search from the predicted state
    return root.best_action()
```

**Environment must expose:** the execution time of each action, so queued actions can be ordered.

### B5. Quantile-regression SAC, QR-SAC (Wurman et al., Nature 2022; GT Sophy) — sketch

**Paper:** Outracing champion Gran Turismo drivers with deep RL.
[Nature](https://www.nature.com/articles/s41586-021-04357-7)

**Method:** SAC whose critic predicts return quantiles, with N-step returns (the supplement lists 32
quantiles and 7-step returns), trained asynchronously from a replay buffer that live PS4 workers fill
at 10 Hz. Transitions with network delays are filtered out.

```python
N_Q, N_STEP = 32, 7
taus = (torch.arange(N_Q) + 0.5) / N_Q

def qrsac_update(batch, pi, Z, Z_targ, alpha, gamma):
    # Z(s, a) -> [N_Q] quantiles of the return distribution
    with no_grad():
        a_n, logp_n = pi.sample(batch.s_n)                       # state N steps ahead
        target = (batch.n_step_return[:, None]
                  + gamma ** N_STEP * (Z_targ(batch.s_n, a_n) - alpha * logp_n[:, None]))
    pred = Z(batch.s, batch.a)                                   # [B, N_Q]
    u = target[:, None, :] - pred[:, :, None]                    # pairwise TD errors
    loss_z = (abs(taus[None, :, None] - (u < 0).float()) * huber(u)).mean()

    a, logp = pi.rsample(batch.s)
    loss_pi = (alpha * logp - Z(batch.s, a).mean(-1)).mean()     # maximize mean of quantiles
    step(loss_z, loss_pi)

def gt_sophy_worker(ps4, policy, replay):
    while True:
        tick = wait_next(period=0.100)                           # 10 Hz
        s = ps4.latest_state()
        a = policy(s); ps4.send(a)
        if ps4.ack_latency(a) > BUDGET:                          # network delay hit this step
            continue                                             # filter the transition
        replay.add(s, a, ...)
```

**Environment must expose:** an acknowledgement timestamp for each action, so late transitions can be
filtered.

### B6. Asynchronous actor and learner (Yuan and Mahmood, ICRA 2022)

**Paper:** Asynchronous Reinforcement Learning for Real-Time Control of Physical Robots.
[arXiv:2203.12759](https://arxiv.org/abs/2203.12759)

**Result:** when updates are expensive, a sequential implementation lets the action cycle "grow
excessively long". The asynchronous version keeps the cycle fixed and wins by a large margin. They split
the learning process into two parallel processes, replay sampling and gradient updates.

```mermaid
flowchart LR
    ENV(["robot / game (real time)"]) <-- "obs / action<br/>fixed cycle" --> ACT["actor process<br/>policy inference only"]
    ACT -- transitions --> RB[("replay buffer")]
    RB --> SMP["sampler process<br/>builds minibatches"]
    SMP -- batches --> UPD["updater process<br/>SAC gradient steps"]
    UPD -- "weights (shared memory)" --> ACT
```

```python
def actor(env, shared_weights, replay, cycle):
    policy = Policy()
    o = env.reset()
    while True:
        t0 = now()
        policy.load(shared_weights.latest())      # non-blocking
        a = policy(o)
        env.send(a)
        sleep_until(t0 + cycle)                   # the cycle never waits on learning
        o2, r = env.observe()
        replay.put((o, a, r, o2)); o = o2

def sampler(replay, batch_q):
    while True: batch_q.put(replay.sample(B))

def updater(batch_q, shared_weights):
    while True:
        sac_update(batch_q.get())
        shared_weights.publish(params())
```

**Environment must expose:** nothing beyond a live step. This is a trainer-side pattern, but VidyaGym's
env must never block on the trainer.

---

## C. Execution schemes

### C1. Elastic real-time clock (rtgym; Bouteiller)

**Source:** [rtgym](https://github.com/yannbouteiller/rtgym), used by [tmrl](https://github.com/trackmania-rl/tmrl)
for TrackMania. Config keys: `time_step_duration`, `start_obs_capture`, `time_step_timeout_factor`,
`act_buf_len`. TrackMania uses 0.05 s, 0.04 s and 1.0, with a 2-action buffer.

```python
class ElasticClock:
    def __init__(self, period, capture_at, timeout_factor):
        self.T, self.c, self.k = period, capture_at, timeout_factor

    def start(self):
        self.t0 = now()

    def step(self, send, capture):
        send()                                         # action applied immediately, held
        sleep_until(self.t0 + self.c)
        obs = capture()                                # captured before the step ends
        sleep_until(self.t0 + self.T)
        if now() - (self.t0 + self.T) > self.k * self.T:
            warn("timeout"); self.t0 = now()           # break elasticity once, restart schedule
        else:
            self.t0 += self.T                          # late steps are paid back by shorter ones
        return obs
```

```text
nominal  |---T---|---T---|---T---|
actual   |---T---|----T+δ----|-T-δ-|    elastic: δ absorbed
timeout  |---T---|-------- > (1+k)T ---------|---T---|   schedule restarts
```

### C2. Action offset pipelining (OpenAI Five; Berner et al., 2019)

**Paper:** Dota 2 with Large Scale Deep RL, Appendix L. [arXiv:1912.06680](https://arxiv.org/abs/1912.06680)

**Method:**
- The game runs at 30 fps; the agent acts every 4th frame, which is 7.5 Hz.
- "The action which the model takes at time \(T+1\) is based upon the observation at time \(T\)."
- A "delay" action parameter, 0–3, picks the frame within the frameskip on which the action lands.
- Resulting reaction time: 5–8 frames, 167–267 ms.

```python
def five_loop(game, model):
    obs = game.observe_bundle(frames=4)
    pending = model.submit(obs)                      # async inference starts
    while not game.over():
        game.run_frames(4, action=current_action)    # engine never waits
        obs = game.observe_bundle(frames=4)
        action, delay = pending.result()             # computed from the PREVIOUS bundle
        current_action = schedule(action, at_frame=delay)
        pending = model.submit(obs)
```

```text
frames   0 1 2 3 | 4 5 6 7 | 8 9 10 11
obs      [ T   ] | [ T+1 ] | [ T+2  ]
infer       ---- T ---->|---- T+1 --->|
apply              a(T) at T+1  a(T+1) at T+2
```

### C3. Self-timed observation and action-rate cap (AlphaStar; Vinyals et al., 2019)

**Paper:** Grandmaster level in StarCraft II. [Nature](https://www.nature.com/articles/s41586-019-1724-z)

**Method:**
- Each action includes *when to observe next*: 370 ms on average, possibly several seconds.
- A monitoring layer caps the agent at 22 non-duplicate actions per 5 s window.
- Live evaluation adds about 110 ms from observation to action. Training was lockstep.

```python
class APMMonitor:
    def __init__(self, limit=22, window=5.0):
        self.limit, self.window, self.log = limit, window, deque()

    def allow(self, action, t):
        while self.log and t - self.log[0][0] > self.window:
            self.log.popleft()
        if any(a == action for _, a in self.log):
            return True                                  # duplicates don't count
        if len(self.log) >= self.limit:
            return False
        self.log.append((t, action)); return True

def alphastar_loop(sc2, agent, mon):
    t = 0
    while not sc2.over():
        obs = sc2.observe(t)
        action, delay = agent(obs)                       # delay = steps until next observation
        if mon.allow(action, sc2.time()):
            sc2.act(action)
        t += delay
```

### C4. Action chunking with temporal ensembling (ACT; Zhao, Kumar, Levine and Finn, RSS 2023)

**Paper:** Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware.
[arXiv:2304.13705](https://arxiv.org/abs/2304.13705)

**Method:** predict a chunk of \(k\) actions every step. Execute a weighted average of every chunk's
prediction for the current step, with weights \(w_i = \exp(-m\,i)\) where \(w_0\) is the oldest prediction.

```python
def act_temporal_ensemble(policy, env, k, m=0.01):
    preds = defaultdict(list)                    # t -> [action predicted for t, oldest first]
    o = env.reset()
    for t in itertools.count():
        chunk = policy(o)                        # actions for t .. t+k-1
        for i, a in enumerate(chunk):
            preds[t + i].append(a)
        cands = preds.pop(t)
        w = np.exp(-m * np.arange(len(cands)))   # w_0 = oldest
        a_t = (w[:, None] * np.stack(cands)).sum(0) / w.sum()
        o = env.step(a_t)
```

```text
step t:      chunk(t-3): . . . a ← oldest, weight 1
             chunk(t-2): . . a
             chunk(t-1): . a
             chunk(t)  : a        ← newest, weight e^{-3m}
executed  =  weighted mean
```

Black et al. (C5) show that averaging fails when chunks are multimodal, for example one chunk going
above an obstacle and the next going below. That motivates C5.

### C5. Real-time chunking, RTC (Black, Galliker and Levine, NeurIPS 2025)

**Paper:** Real-Time Execution of Action Chunking Flow Policies.
[arXiv:2506.07339](https://arxiv.org/abs/2506.07339). The pseudocode follows the paper's **Algorithm 1**.

**Equations:**
- Inference delay \(d = \lfloor \delta / \Delta t \rfloor\).
- Soft mask (Eq. 5):
  \(W_i = 1\) if \(i<d\); \(W_i = c_i \frac{e^{c_i}-1}{e-1}\) if \(d \le i < H-s\); \(W_i = 0\) otherwise,
  with \(c_i = \frac{H-s-i}{H-s-d+1}\).
- Guided velocity (ΠGDM, Eq. 2–4):
  \(v + \min\!\big(\beta, \frac{1-\tau}{\tau r_\tau^2}\big)(Y - \hat A^1)^\top \mathrm{diag}(W)\, \frac{\partial \hat A^1}{\partial A^\tau}\),
  where \(\hat A^1 = A^\tau + (1-\tau) v\) and \(r_\tau^2 = \frac{(1-\tau)^2}{\tau^2 + (1-\tau)^2}\).

```python
# Shared state, guarded by mutex M with condition C
t, A_cur, o_cur = 0, A_init, None

def get_action(o_next):                      # called by the controller every Δt
    global t, o_cur
    with M:
        t += 1
        o_cur = o_next
        C.notify()
        return A_cur[t - 1]

def inference_loop(pi, H, s_min, d_init, b, n, beta):
    global t, A_cur
    Q = deque([d_init], maxlen=b)            # recent observed delays
    with M:
        while True:
            C.wait_for(lambda: t >= s_min)
            s = t                            # actions executed since last inference began
            A_prev = A_cur[s:H]              # drop what already ran
            o = o_cur
            d = max(Q)                       # conservative delay forecast
            M.release()
            A_new = guided_inference(pi, o, A_prev, d, s, H, n, beta)
            M.acquire()
            A_cur = A_new                    # swap as soon as ready
            t = t - s                        # re-index into the new chunk
            Q.append(t)                      # observed delay

def soft_mask(H, s, d):
    W = np.zeros(H)
    for i in range(H):
        if i < d:
            W[i] = 1.0
        elif i < H - s:
            c = (H - s - i) / (H - s - d + 1)
            W[i] = c * (np.exp(c) - 1) / (np.e - 1)
    return W

def guided_inference(pi, o, A_prev, d, s, H, n, beta):
    W = soft_mask(H, s, d)
    Y = right_pad(A_prev, H)
    A = torch.randn(H, M_dim)                # A^0 ~ N(0, I)
    for k in range(n):
        tau = k / n
        A = A.detach().requires_grad_()
        v = pi.velocity(A, o, tau)
        A1_hat = A + (1 - tau) * v                              # Eq. 3
        e = (Y - A1_hat) * W[:, None]                           # weighted error
        g = torch.autograd.grad(A1_hat, A, grad_outputs=e)[0]   # vector-Jacobian product
        r2 = (1 - tau) ** 2 / (tau ** 2 + (1 - tau) ** 2)       # Eq. 4
        w = min(beta, (1 - tau) / (tau * r2)) if tau > 0 else beta
        A = A + (1 / n) * (v + w * g)                           # Euler step with guidance
    return A.detach()
```

```text
H = 16, s = 5, d = 4 (values from Eq. 5)
i:      0  1  2  3 | 4   5   6   7   8   9   10  | 11 12 13 14 15
W:      1  1  1  1 | .71 .49 .32 .19 .10 .04 .01 | 0  0  0  0  0
        frozen (d) |   soft guidance             |  free (s)
```

### C6. Training-time RTC (Physical Intelligence, 2025) — sketch

**Paper:** Training-Time Action Conditioning for Efficient Real-Time Chunking.
[arXiv:2512.05964](https://arxiv.org/abs/2512.05964)

**Method:** "simulating inference delay at training time and conditioning on action prefixes directly".
There is no inference overhead. Delays are sampled uniformly from 0 to 10 during training, which supports
200 ms on a 50 Hz robot.

```python
def train_step_prefix(model, obs, chunk, max_d=10):           # chunk: [H, M]
    d = random.randint(0, max_d)
    prefix = chunk[:d]                                        # what would already be committed
    eps = torch.randn_like(chunk)
    tau = torch.rand(())
    noisy = (1 - tau) * eps + tau * chunk
    noisy[:d] = prefix                                        # prefix given clean, not denoised
    v_pred = model(noisy, obs, tau, prefix_len=d)
    loss = ((v_pred[d:] - (chunk - eps)[d:]) ** 2).mean()     # learn only the continuation
    return loss

def act(model, obs, committed):                               # committed = actions in flight
    return sample_with_prefix(model, obs, prefix=committed)
```

### C7. Streamed chunks and hybrid thinking (Lumine; ByteDance Seed, 2025) — sketch

**Paper:** Lumine. [arXiv:2511.08892](https://arxiv.org/abs/2511.08892)

**Method:**
- Observe at 5 Hz. The VLM emits 6 action chunks of 33 ms each, which is 30 Hz control.
- Each chunk holds 0–4 keys; keys missing from the next chunk are released.
- A chunk executes as soon as its terminating `;` is decoded.
- The model "thinks" (emits reasoning first) only when needed.
- KV cache is reused, keeping the 20 most recent steps.

```python
def lumine_loop(game, vlm):
    ctx = Context(max_steps=20)
    while True:
        t0 = now()
        frame = game.capture()                       # ~200 ms stale by the time actions finish
        ctx.add_frame(frame)
        slot = t0
        for token_chunk in vlm.stream(ctx):          # yields at each ';'
            if token_chunk.is_reasoning:
                ctx.add_reasoning(token_chunk)       # rare; may overrun 200 ms
                continue
            keys = parse(token_chunk)                # ≤ 4 keys + mouse delta
            sleep_until(slot)
            game.hold(keys); game.release_all_except(keys)
            slot += 0.033
        sleep_until(t0 + 0.200)
```

---

## D. Learning from data

### D1. Delay-shifted behavioral cloning (SIMA; SIMA Team, 2024) — sketch

**Paper:** Scaling Instructable Agents Across Many Simulated Worlds, §3.4.1.
[arXiv:2404.10179](https://arxiv.org/abs/2404.10179)

**Method:** "predicting actions that are offset in time relative to the visual input … and mirror this
offset during evaluation by appropriate buffering". The policy outputs sequences of 8 actions.

```python
def sima_dataset(episodes, offset, chunk=8):
    for ep in episodes:
        for t in range(len(ep.frames) - offset - chunk):
            yield (ep.frames[t], ep.instruction), ep.actions[t + offset : t + offset + chunk]

def sima_eval(game, policy, offset):
    q = deque()
    while True:
        f = game.capture()
        q.extend(policy(f, instruction))            # 8 actions
        # buffering so the first action lands `offset` steps after f, as in training
        game.apply(q.popleft() if len(q) > 0 else NOOP)
```

### D2. Inverse dynamics pseudo-labeling (VPT; Baker et al., 2022)

**Paper:** Video PreTraining. [arXiv:2206.11795](https://arxiv.org/abs/2206.11795)

**Method:**
1. Train a non-causal inverse dynamics model (IDM) on 1,962 hours of contractor video with recorded
   keyboard and mouse actions.
2. Label about 70k hours of internet video with it.
3. Train a causal policy by behavioral cloning at 20 Hz on the native interface.
4. Fine-tune with BC or RL.

```python
idm = IDM()                                          # sees past AND future frames
for clip, acts in contractor_data:                   # 128-frame clips
    loss = ce(idm(clip), acts); step(loss)

pseudo = []
for video in internet_videos:
    for clip in sliding_windows(video, 128, stride=64):
        pseudo.append((clip, idm(clip)))             # label the center of each window

policy = CausalPolicy()                              # past frames only
for clip, acts in pseudo:
    loss = ce(policy(clip), acts); step(loss)
# optional: RL fine-tune with KL to the BC prior
```

Human reaction delay is already baked into the labels, so the policy learns to act at human latency.

### D3. Flow-matching chunk BC (NitroGen; Magne et al., 2026)

**Paper:** NitroGen. [arXiv:2601.02427](https://arxiv.org/abs/2601.02427)

**Method:**
- Model: a SigLIP 2 encoder on one 256×256 frame, and a DiT action head that generates 16-action chunks.
- Training uses conditional flow matching with \(a_\tau = (1-\tau)\,\epsilon + \tau\, a\).
- Inference uses 16 denoising steps.
- Data: 40k hours from more than 1,000 games, labeled from on-screen input overlays.

```python
def nitrogen_loss(model, frame, chunk):              # chunk: [16, 24] gamepad actions
    eps = torch.randn_like(chunk)
    tau = torch.rand(())
    a_tau = (1 - tau) * eps + tau * chunk
    v = model(a_tau, encode(frame), tau)
    return ((v - (chunk - eps)) ** 2).mean()

def nitrogen_sample(model, frame, steps=16):
    a = torch.randn(16, 24)
    z = encode(frame)
    for k in range(steps):
        a = a + (1 / steps) * model(a, z, k / steps)
    return a                                          # pair with C5 or C6 for live play
```

### D4. World model and imagination training (DIAMOND, Alonso et al., 2024; DreamerV3, Hafner et al., 2023)

**Papers:** [arXiv:2405.12399](https://arxiv.org/abs/2405.12399), [arXiv:2301.04104](https://arxiv.org/abs/2301.04104).
The pseudocode follows DIAMOND's **Algorithm 1** structure: collect, update the model, train in
imagination, repeat.

```python
def world_model_training(env, policy, wm, rew_model, iters):
    D = []
    for _ in range(iters):
        D += rollout(env, policy, steps=N_COLLECT)      # only this touches the real game, at 1×
        for _ in range(N_WM):
            wm.update(sample(D))                        # diffusion (DIAMOND) / RSSM (Dreamer)
            rew_model.update(sample(D))                 # reward + termination
        for _ in range(N_AC):
            o0 = sample(D).obs
            traj = imagine(wm, rew_model, policy, o0, horizon=15)   # free of real time
            actor_critic_update(policy, traj)           # λ-returns
    return policy
```

When the real game runs at 1×, collection is the bottleneck and the model learns as fast as the GPU
allows. Delays can be simulated inside the imagined rollouts with A1 or A4.

---

## E. Slow/fast systems

### E1. Slow planner every k steps (SIMA 2; SIMA Team, 2025)

**Paper:** [arXiv:2512.04797](https://arxiv.org/abs/2512.04797). Gemini Flash-Lite acts, because of
latency. Gemini Pro "operates at a slower cadence, reasoning over the recent video history every \(k\)
steps to issue natural language instructions", and writes a text summary that serves as its memory.

```python
def hierarchical_loop(game, fast, slow, k):
    instr, memory, frames = user_goal, "", []
    for t in itertools.count():
        f = game.capture(); frames.append(f)
        if t % k == 0:
            job = slow.submit(frames[-W:], memory, user_goal)     # async; never blocks acting
        if job.done():
            instr, memory = job.result()                          # new instruction + summary
        game.apply_chunk(fast(f, instr))                          # real-time path
```

### E2. TORSI (RealtimeBench, 2026)

**Paper:** The World Won't Wait. [arXiv:2610.20665](https://arxiv.org/abs/2610.20665)

**Method:**
1. A fast student plays live on feedback tasks.
2. A slow teacher analyzes failures and *tests corrections from saved states in paused or slowed games*.
3. The teacher writes guidance: prompt instructions and conditional action rules.
4. The guidance is accepted only if validation scores improve.

The student never calls the teacher during play. Two rounds raised Jev from 13.51 to 24.19.

```mermaid
flowchart LR
    S["student plays live<br/>(feedback tasks)"] --> T["trajectories with<br/>latency + action age"]
    T --> P["teacher practices<br/>from saved states, paused"]
    P --> G["candidate guidance h'"]
    G --> V{"validation score<br/>improves?"}
    V -- yes --> S2["adopt h' → next round"]
    V -- no --> S
```

```python
def torsi(student, teacher, h, rounds, feedback, val):
    for k in range(rounds):
        trajs = [play_live(student, task, guidance=h) for task in feedback]
        notes = teacher.analyze(trajs)                           # timing errors, mechanics, plans
        trials = [teacher.practice(state, paused=True) for state in failure_states(trajs)]
        h_new = teacher.write_guidance(h, notes, trials)
        if score(student, val, h_new) > score(student, val, h):
            h = h_new
    return h
```

---

## What VidyaGym must expose so all of the above work

Every method above needs one or more of these per-step fields. The planned environment in
[REAL_TIME_STEPPING.md](REAL_TIME_STEPPING.md) provides them through the action buffer,
`info["timing"]` and the latency probe.

| Field | Used by |
|---|---|
| `pending` action buffer in the observation | A1, A3, A4, B1, B2, C1 |
| `obs_delay` \(\omega\), `act_delay` \(\alpha\) (steps) | A4, B2, B4 |
| `decide_ms` (\(t_{AS}\)) | B3, C5 (delay forecast) |
| capture time and game frame index per observation | A2, A6, D1 |
| action acknowledgement time | B5 (filtering), A4 |
| `late` flag from the elastic clock | B5, C1 |
| measured delay histogram per host | A6, C6 |