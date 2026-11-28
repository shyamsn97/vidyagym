// VidyaGym bridge for Slay the Spire 2: the protocol server and the game-thread loop.
//
// The network thread (serve/dispatch) never touches game objects: it queues jobs for the game
// thread (on_game_thread) and copies the latest snapshot the game thread wrote. The game thread
// runs OnFrame from SceneTree.ProcessFrame: queued jobs, apply_pending, readiness, snapshot_state.
// See bridge/PROTOCOL.md (vidyagym bridge spec) for the wire format.

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Modding;

namespace VidyagymSts2;

[ModInitializer("Init")]
public static class Bridge
{
    public const int Protocol = 3;
    public const string BridgeVersion = "0.1.0";
    public const int DefaultPort = 7791;

    static readonly ConcurrentQueue<Action> Jobs = new();
    static readonly object SnapLock = new();
    static readonly Stopwatch Clock = Stopwatch.StartNew();
    static string _snapshot = "{}";
    static int _port;
    static double _lastFrameMs;
    static double _frameIntervalMs = 16.7;

    public static void Init()
    {
        try
        {
            _port = DefaultPort;
            var env = System.Environment.GetEnvironmentVariable("VIDYAGYM_BRIDGE_PORT");
            if (!string.IsNullOrEmpty(env) && int.TryParse(env, out var p) && p > 0 && p < 65536) _port = p;
            Patches.Apply();
            Game.Init();
            var tree = (SceneTree)Engine.GetMainLoop();
            tree.Connect(SceneTree.SignalName.ProcessFrame, Callable.From(OnFrame));
            var thread = new Thread(() => Serve(_port)) { IsBackground = true, Name = "vidyagym-bridge" };
            thread.Start();
        }
        catch (Exception e)
        {
            Log("failed to start: " + e);
        }
    }

    public static void Log(string message) => GD.Print("[vidyagym] " + message);

    public static double NowMs => Clock.Elapsed.TotalMilliseconds;

    // ---- game thread ------------------------------------------------------------------------

    static void OnFrame()
    {
        double now = NowMs;
        if (_lastFrameMs > 0) _frameIntervalMs = 0.9 * _frameIntervalMs + 0.1 * (now - _lastFrameMs);
        _lastFrameMs = now;
        int n = 0;
        while (n++ < 16 && Jobs.TryDequeue(out var job))
        {
            try { job(); }
            catch (Exception e) { Log("game-thread job failed: " + e); }
        }
        try
        {
            Game.OnFrame();
            var snap = Game.SnapshotState();
            snap["frame_interval_ms"] = Math.Round(_frameIntervalMs, 2);
            snap["frames"] = (long)Engine.GetProcessFrames();
            snap["tick"] = (long)Engine.GetProcessFrames();
            var text = snap.ToJsonString();
            lock (SnapLock) _snapshot = text;
        }
        catch (Exception e)
        {
            Log("frame update failed: " + e);
        }
    }

    /// Queue `job` for the game thread and wait for its result (network thread).
    static JsonObject OnGameThread(Func<Task<JsonObject>> job, double timeoutS)
    {
        var tcs = new TaskCompletionSource<JsonObject>(TaskCreationOptions.RunContinuationsAsynchronously);
        Jobs.Enqueue(() =>
        {
            Task<JsonObject> task;
            try { task = job(); }
            catch (Exception e) { tcs.TrySetException(e); return; }
            task.ContinueWith(t =>
            {
                if (t.IsFaulted) tcs.TrySetException(t.Exception!.InnerException ?? t.Exception);
                else if (t.IsCanceled) tcs.TrySetException(new Exception("cancelled"));
                else tcs.TrySetResult(t.Result);
            }, TaskContinuationOptions.ExecuteSynchronously);
        });
        if (!tcs.Task.Wait(TimeSpan.FromSeconds(timeoutS)))
            throw new TimeoutException($"game thread did not answer within {timeoutS}s");
        return tcs.Task.Result;
    }

    // ---- network thread ---------------------------------------------------------------------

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
            Log($"cannot listen on 127.0.0.1:{port}: {e.Message}");
            return;
        }
        Log($"bridge {BridgeVersion} listening on 127.0.0.1:{port}");
        while (true)
        {
            TcpClient client;
            try { client = listener.AcceptTcpClient(); }
            catch (Exception e) { Log("accept failed: " + e.Message); Thread.Sleep(100); continue; }
            Log("client connected");
            try
            {
                client.NoDelay = true;
                using var stream = client.GetStream();
                using var reader = new StreamReader(stream, new UTF8Encoding(false));
                using var writer = new StreamWriter(stream, new UTF8Encoding(false)) { NewLine = "\n", AutoFlush = true };
                string? line;
                while ((line = reader.ReadLine()) != null)
                {
                    if (line.Trim().Length == 0) continue;
                    string reply;
                    try { reply = Dispatch(line); }
                    catch (Exception e)
                    {
                        var inner = e is AggregateException ae && ae.InnerException != null ? ae.InnerException : e;
                        Log("request failed: " + inner);
                        reply = new JsonObject { ["error"] = inner.Message }.ToJsonString();
                    }
                    writer.WriteLine(reply);
                }
            }
            catch (Exception e) { Log("client error: " + e.Message); }
            finally
            {
                client.Close();
                Jobs.Enqueue(Game.ReleaseInputs);
                Log("client disconnected");
            }
        }
    }

    static string Dispatch(string line)
    {
        var request = JsonNode.Parse(line) as JsonObject ?? throw new Exception("request is not a JSON object");
        string cmd = request["cmd"]?.GetValue<string>() ?? throw new Exception("missing cmd");
        switch (cmd)
        {
            case "hello":
                return Hello().ToJsonString();
            case "reset":
            {
                long? seed = request["seed"] is JsonValue sv && sv.TryGetValue<long>(out var s) ? s : null;
                var options = request["options"] as JsonObject ?? new JsonObject();
                var opts = (JsonObject)options.DeepClone();
                return OnGameThread(() => Game.Reset(seed, opts), 115).ToJsonString();
            }
            case "act":
            {
                long seq = request["seq"]?.GetValue<long>() ?? throw new Exception("act needs seq");
                var action = request["action"] as JsonObject ?? throw new Exception("act needs an action object");
                Game.Act(seq, (JsonObject)action.DeepClone());
                return new JsonObject { ["seq"] = seq }.ToJsonString();
            }
            case "observe":
                return Observe();
            case "close":
                Jobs.Enqueue(Game.ReleaseInputs);
                return new JsonObject { ["ok"] = true }.ToJsonString();
            case "catalog":
                return OnGameThread(() => Task.FromResult(Catalog.Build()), 30).ToJsonString();
            default:
                throw new Exception($"unknown cmd '{cmd}'");
        }
    }

    static JsonObject Hello() => new()
    {
        ["protocol"] = Protocol,
        ["game"] = "sts2",
        ["game_version"] = Game.GameVersion,
        ["bridge_version"] = BridgeVersion,
        ["capabilities"] = new JsonObject
        {
            ["reset"] = "construct",
            ["events_lossless"] = true,
            ["deterministic"] = false,
            ["snapshot"] = false,
            ["ready"] = true,
            ["frame_times"] = true,
        },
    };

    /// The newest snapshot plus the events since the last observe, with their ages.
    static string Observe()
    {
        string snap;
        lock (SnapLock) snap = _snapshot;
        var reply = JsonNode.Parse(snap) as JsonObject ?? new JsonObject();
        reply["events"] = Game.DrainEvents(NowMs);
        return reply.ToJsonString();
    }
}
