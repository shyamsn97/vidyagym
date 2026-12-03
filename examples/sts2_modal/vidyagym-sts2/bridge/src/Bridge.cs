using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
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

	private static readonly ConcurrentQueue<Action> Jobs = new ConcurrentQueue<Action>();

	private static readonly object SnapLock = new object();

	private static readonly Stopwatch Clock = Stopwatch.StartNew();

	private static string _snapshot = "{}";

	private static int _port;

	private static volatile bool _live;

	private static double _lastFrameMs;

	private static double _frameIntervalMs = 16.7;

	public static double NowMs => Clock.Elapsed.TotalMilliseconds;

	public static void Init()
	{
		//IL_0048: Unknown result type (might be due to invalid IL or missing references)
		//IL_006d: Unknown result type (might be due to invalid IL or missing references)
		//IL_0073: Unknown result type (might be due to invalid IL or missing references)
		try
		{
			_port = 7791;
			string environmentVariable = System.Environment.GetEnvironmentVariable("VIDYAGYM_BRIDGE_PORT");
			if (!string.IsNullOrEmpty(environmentVariable) && int.TryParse(environmentVariable, out var result) && result > 0 && result < 65536)
			{
				_port = result;
			}
			Patches.Apply();
			Game.Init();
			((GodotObject)(SceneTree)Engine.GetMainLoop()).Connect(SceneTree.SignalName.ProcessFrame, Callable.From((Action)OnFrame), 0u);
			Thread thread = new Thread((ThreadStart)delegate
			{
				Serve(_port);
			});
			thread.IsBackground = true;
			thread.Name = "vidyagym-bridge";
			thread.Start();
		}
		catch (Exception ex)
		{
			Log("failed to start: " + ex);
		}
	}

	public static void Log(string message)
	{
		GD.Print("[vidyagym] " + message);
	}

	private static void OnFrame()
	{
		if (!_live)
		{
			try
			{
				_live = MegaCrit.Sts2.Core.Nodes.NGame.Instance != null && MegaCrit.Sts2.Core.Nodes.NGame.Instance.MainMenu != null && MegaCrit.Sts2.Core.Saves.SaveManager.Instance.Progress != null;
			}
			catch
			{
			}
			if (!_live)
			{
				return;
			}
			Log("main menu is live; opening bridge socket");
		}
		double nowMs = NowMs;
		if (_lastFrameMs > 0.0)
		{
			_frameIntervalMs = 0.9 * _frameIntervalMs + 0.1 * (nowMs - _lastFrameMs);
		}
		_lastFrameMs = nowMs;
		int num = 0;
		Action result;
		while (num++ < 16 && Jobs.TryDequeue(out result))
		{
			try
			{
				result();
			}
			catch (Exception ex)
			{
				Log("game-thread job failed: " + ex);
			}
		}
		try
		{
			Game.OnFrame();
			JsonObject jsonObject = Game.SnapshotState();
			jsonObject["frame_interval_ms"] = Math.Round(_frameIntervalMs, 2);
			jsonObject["frames"] = (long)Engine.GetProcessFrames();
			jsonObject["tick"] = (long)Engine.GetProcessFrames();
			string snapshot = jsonObject.ToJsonString();
			lock (SnapLock)
			{
				_snapshot = snapshot;
			}
		}
		catch (Exception ex2)
		{
			Log("frame update failed: " + ex2);
		}
	}

	private static JsonObject OnGameThread(Func<Task<JsonObject>> job, double timeoutS)
	{
		TaskCompletionSource<JsonObject> tcs = new TaskCompletionSource<JsonObject>(TaskCreationOptions.RunContinuationsAsynchronously);
		Jobs.Enqueue(delegate
		{
			Task<JsonObject> task;
			try
			{
				task = job();
			}
			catch (Exception exception)
			{
				tcs.TrySetException(exception);
				return;
			}
			task.ContinueWith(delegate(Task<JsonObject> t)
			{
				if (t.IsFaulted)
				{
					tcs.TrySetException(t.Exception.InnerException ?? t.Exception);
				}
				else if (t.IsCanceled)
				{
					tcs.TrySetException(new Exception("cancelled"));
				}
				else
				{
					tcs.TrySetResult(t.Result);
				}
			}, TaskContinuationOptions.ExecuteSynchronously);
		});
		if (!tcs.Task.Wait(TimeSpan.FromSeconds(timeoutS)))
		{
			throw new TimeoutException($"game thread did not answer within {timeoutS}s");
		}
		return tcs.Task.Result;
	}

	private static void Serve(int port)
	{
		while (!_live)
		{
			Thread.Sleep(100);
		}
		TcpListener tcpListener;
		try
		{
			tcpListener = new TcpListener(IPAddress.Loopback, port);
			tcpListener.Start();
		}
		catch (Exception ex)
		{
			Log($"cannot listen on 127.0.0.1:{port}: {ex.Message}");
			return;
		}
		Log($"bridge {"0.1.0"} listening on 127.0.0.1:{port}");
		while (true)
		{
			TcpClient tcpClient;
			try
			{
				tcpClient = tcpListener.AcceptTcpClient();
			}
			catch (Exception ex2)
			{
				Log("accept failed: " + ex2.Message);
				Thread.Sleep(100);
				continue;
			}
			Log("client connected");
			try
			{
				tcpClient.NoDelay = true;
				using NetworkStream stream = tcpClient.GetStream();
				using StreamReader streamReader = new StreamReader(stream, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
				using StreamWriter streamWriter = new StreamWriter(stream, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false))
				{
					NewLine = "\n",
					AutoFlush = true
				};
				string text;
				while ((text = streamReader.ReadLine()) != null)
				{
					if (text.Trim().Length != 0)
					{
						string value;
						try
						{
							value = Dispatch(text);
						}
						catch (Exception ex3)
						{
							Exception ex4 = ((ex3 is AggregateException { InnerException: not null } ex5) ? ex5.InnerException : ex3);
							Log("request failed: " + ex4);
							value = new JsonObject { ["error"] = ex4.Message }.ToJsonString();
						}
						streamWriter.WriteLine(value);
					}
				}
			}
			catch (Exception ex6)
			{
				Log("client error: " + ex6.Message);
			}
			finally
			{
				tcpClient.Close();
				Jobs.Enqueue(Game.ReleaseInputs);
				Log("client disconnected");
			}
		}
	}

	private static string Dispatch(string line)
	{
		JsonObject jsonObject = (JsonNode.Parse(line) as JsonObject) ?? throw new Exception("request is not a JSON object");
		string text = jsonObject["cmd"]?.GetValue<string>() ?? throw new Exception("missing cmd");
		switch (text)
		{
		case "hello":
			return Hello().ToJsonString();
		case "reset":
		{
			long value2;
			long? seed = ((jsonObject["seed"] is JsonValue jsonValue && jsonValue.TryGetValue<long>(out value2)) ? new long?(value2) : ((long?)null));
			JsonObject jsonObject3 = (jsonObject["options"] as JsonObject) ?? new JsonObject();
			JsonObject opts = (JsonObject)jsonObject3.DeepClone();
			return OnGameThread(() => Game.Reset(seed, opts), 115.0).ToJsonString();
		}
		case "act":
		{
			long value = (jsonObject["seq"] ?? throw new Exception("act needs seq")).GetValue<long>();
			JsonObject jsonObject2 = (jsonObject["action"] as JsonObject) ?? throw new Exception("act needs an action object");
			Game.Act(value, (JsonObject)jsonObject2.DeepClone());
			return new JsonObject { ["seq"] = value }.ToJsonString();
		}
		case "observe":
			return Observe();
		case "close":
			Jobs.Enqueue(Game.ReleaseInputs);
			return new JsonObject { ["ok"] = true }.ToJsonString();
		case "catalog":
			return OnGameThread(() => Task.FromResult(Catalog.Build()), 30.0).ToJsonString();
		default:
			throw new Exception("unknown cmd '" + text + "'");
		}
	}

	private static JsonObject Hello()
	{
		return new JsonObject
		{
			["protocol"] = 3,
			["game"] = "sts2",
			["game_version"] = Game.GameVersion,
			["bridge_version"] = "0.1.0",
			["capabilities"] = new JsonObject
			{
				["reset"] = "construct",
				["events_lossless"] = true,
				["deterministic"] = false,
				["snapshot"] = false,
				["ready"] = true,
				["frame_times"] = true
			}
		};
	}

	private static string Observe()
	{
		string snapshot;
		lock (SnapLock)
		{
			snapshot = _snapshot;
		}
		JsonObject obj = (JsonNode.Parse(snapshot) as JsonObject) ?? new JsonObject();
		obj["events"] = Game.DrainEvents(NowMs);
		return obj.ToJsonString();
	}
}
