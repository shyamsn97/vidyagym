using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace VidyagymVS
{
    /// <summary>The network side of the bridge: one client at a time, newline-delimited JSON.
    /// Runs on its own thread and never touches Unity objects; game work goes through
    /// <see cref="GameThread"/>.</summary>
    public static class Server
    {
        public const int Protocol = 3;
        public const string BridgeVersion = "0.1.0";

        static readonly Stopwatch Clock = Stopwatch.StartNew();
        public static double NowMs => Clock.Elapsed.TotalMilliseconds;

        // Shared state between the network thread and the game thread, guarded by Lock.
        public static readonly object Lock = new object();
        public static int Epoch;
        public static long? PendingSeq;
        public static JObject PendingAction;
        public static long? AppliedSeq;      // newest action applied when Snapshot was read
        public static long? LastActSeq;      // newest action received
        public static JObject Snapshot;        // latest state, built on the game thread
        public static string Choices = "";     // latest text of the level-up choices
        public static long Tick;
        public static long Frames;
        public static double FrameIntervalMs;
        public static string GameVersion = "unknown";
        static readonly List<Event> Events = new List<Event>();
        static long _eventSeq;

        struct Event { public long Seq; public string Kind; public long Tick; public JObject Payload; public double At; }

        public static void Log(string message) => Plugin.Log(message);

        public static void Start(int port)
        {
            var thread = new Thread(() => Serve(port)) { IsBackground = true, Name = "vidyagym-bridge" };
            thread.Start();
        }

        /// <summary>serve(port): accept one client at a time, read a line, dispatch, write the reply.</summary>
        static void Serve(int port)
        {
            TcpListener listener;
            try
            {
                listener = new TcpListener(IPAddress.Loopback, port);
                listener.Start();
            }
            catch (Exception e)
            {
                Log($"could not listen on 127.0.0.1:{port}: {e.Message}");
                return;
            }
            Log($"vidyagym bridge listening on 127.0.0.1:{port}");
            while (true)
            {
                TcpClient client;
                try { client = listener.AcceptTcpClient(); }
                catch (Exception e) { Log("accept failed: " + e.Message); Thread.Sleep(200); continue; }
                client.NoDelay = true;
                Log("client connected");
                try
                {
                    using (client)
                    using (var stream = client.GetStream())
                    using (var reader = new StreamReader(stream, new UTF8Encoding(false)))
                    using (var writer = new StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true, NewLine = "\n" })
                    {
                        string line;
                        while ((line = reader.ReadLine()) != null)
                        {
                            if (line.Trim().Length == 0) continue;
                            JObject reply;
                            try { reply = Dispatch(JObject.Parse(line)); }
                            catch (Exception e)
                            {
                                Log("protocol error: " + e);
                                reply = new JObject { ["error"] = e.Message };
                            }
                            writer.WriteLine(reply.ToString(Formatting.None));
                        }
                    }
                }
                catch (Exception e) { Log("client error: " + e.Message); }
                Log("client disconnected");
                ReleaseInputs();
            }
        }

        /// <summary>dispatch(request): route cmd to the functions below.</summary>
        static JObject Dispatch(JObject request)
        {
            string cmd = (string)request["cmd"];
            switch (cmd)
            {
                case "hello": return Hello();
                case "reset": return Reset(request["seed"], request["options"] as JObject ?? new JObject());
                case "act": return Act((long)request["seq"], request["action"] as JObject ?? new JObject());
                case "observe": return Observe();
                case "close": ReleaseInputs(); return new JObject { ["ok"] = true };
                default:
                    Log($"unknown cmd {cmd}");
                    return new JObject { ["error"] = $"unknown cmd: {cmd}" };
            }
        }

        static JObject Hello()
        {
            return new JObject
            {
                ["protocol"] = Protocol,
                ["game"] = "vampire-survivors",
                ["game_version"] = GameVersion,
                ["bridge_version"] = BridgeVersion,
                ["capabilities"] = new JObject
                {
                    ["reset"] = "construct",
                    ["events_lossless"] = true,
                    ["deterministic"] = false,
                    ["ready"] = false,
                    ["frame_times"] = true,
                },
            };
        }

        /// <summary>reset(seed, options): runs on the game thread; this thread waits for it.</summary>
        static JObject Reset(JToken seed, JObject options)
        {
            ReleaseInputs();
            int? seedValue = seed == null || seed.Type == JTokenType.Null ? (int?)null : (int)(long)seed;
            return GameThread.Run(done => Game.BeginReset(seedValue, options, done), TimeSpan.FromSeconds(170));
        }

        /// <summary>act(seq, action): store as pending and reply at once.</summary>
        static JObject Act(long seq, JObject action)
        {
            lock (Lock)
            {
                PendingSeq = seq;
                PendingAction = action;
                LastActSeq = seq;
            }
            return new JObject { ["seq"] = seq };
        }

        /// <summary>observe(): copy the latest snapshot and drain the events, with ages.</summary>
        static JObject Observe()
        {
            lock (Lock)
            {
                // Normally the game has already applied the last action. During an engine hitch
                // (asset loads take 80-120 ms at wave changes) wait, bounded, for the frame that
                // applies it rather than report a stale observation.
                double deadline = NowMs + 250;
                while (LastActSeq.HasValue && (!AppliedSeq.HasValue || AppliedSeq.Value < LastActSeq.Value) && NowMs < deadline)
                    Monitor.Wait(Lock, TimeSpan.FromMilliseconds(Math.Max(1, deadline - NowMs)));
                double now = NowMs;
                var events = new JArray();
                foreach (var e in Events)
                {
                    var item = new JObject
                    {
                        ["seq"] = e.Seq,
                        ["kind"] = e.Kind,
                        ["tick"] = e.Tick,
                        ["age_ms"] = Math.Max(0.0, now - e.At),
                    };
                    if (e.Payload != null) item["payload"] = e.Payload;
                    events.Add(item);
                }
                Events.Clear();
                return new JObject
                {
                    ["epoch"] = Epoch,
                    ["seq"] = AppliedSeq.HasValue ? (JToken)AppliedSeq.Value : JValue.CreateNull(),
                    ["tick"] = Tick,
                    ["state"] = Snapshot != null ? Snapshot.DeepClone() : new JObject(),
                    ["choices"] = Choices,
                    ["events"] = events,
                    ["frame_interval_ms"] = FrameIntervalMs,
                    ["frames"] = Frames,
                    ["info"] = new JObject(),
                };
            }
        }

        public static void ReleaseInputs()
        {
            lock (Lock)
            {
                PendingSeq = null;
                PendingAction = null;
                LastActSeq = null;
            }
            Game.ReleaseHeld();
        }

        /// <summary>event(kind, payload): append an event; observe turns `at` into age_ms.</summary>
        public static void Emit(string kind, JObject payload = null)
        {
            lock (Lock)
            {
                Events.Add(new Event { Seq = _eventSeq++, Kind = kind, Tick = Tick, Payload = payload, At = NowMs });
            }
        }

        /// <summary>Start a new episode: bump the epoch, zero seq and events.</summary>
        public static int NewEpoch()
        {
            lock (Lock)
            {
                Epoch += 1;
                PendingSeq = null;
                PendingAction = null;
                AppliedSeq = null;
                LastActSeq = null;
                Events.Clear();
                _eventSeq = 0;
                return Epoch;
            }
        }
    }

    /// <summary>on_game_thread(job): queue work for Unity's update loop and wait for its reply.</summary>
    public static class GameThread
    {
        static readonly Queue<Action> Jobs = new Queue<Action>();

        public static JObject Run(Action<Action<JObject>> start, TimeSpan timeout)
        {
            JObject result = null;
            var done = new ManualResetEventSlim(false);
            lock (Jobs)
            {
                Jobs.Enqueue(() => start(reply => { result = reply; done.Set(); }));
            }
            if (!done.Wait(timeout))
            {
                Game.CancelReset();
                return new JObject { ["error"] = $"timed out after {timeout.TotalSeconds:0} s on the game thread" };
            }
            return result;
        }

        public static void Pump()
        {
            while (true)
            {
                Action job;
                lock (Jobs)
                {
                    if (Jobs.Count == 0) return;
                    job = Jobs.Dequeue();
                }
                try { job(); }
                catch (Exception e) { Plugin.Log("game-thread job failed: " + e); }
            }
        }
    }
}
