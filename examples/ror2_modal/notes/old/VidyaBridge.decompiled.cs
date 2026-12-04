using System;
using System.Collections;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Versioning;
using System.Text;
using System.Threading;
using BepInEx;
using BepInEx.Logging;
using HarmonyLib;
using RoR2;
using UnityEngine;
using UnityEngine.SceneManagement;

[assembly: CompilationRelaxations(8)]
[assembly: RuntimeCompatibility(WrapNonExceptionThrows = true)]
[assembly: Debuggable(DebuggableAttribute.DebuggingModes.IgnoreSymbolStoreSequencePoints)]
[assembly: TargetFramework(".NETStandard,Version=v2.1", FrameworkDisplayName = ".NET Standard 2.1")]
[assembly: AssemblyCompany("VidyaBridge")]
[assembly: AssemblyConfiguration("Release")]
[assembly: AssemblyFileVersion("1.0.0.0")]
[assembly: AssemblyInformationalVersion("1.0.0")]
[assembly: AssemblyProduct("VidyaBridge")]
[assembly: AssemblyTitle("VidyaBridge")]
[assembly: AssemblyVersion("1.0.0.0")]
namespace VidyaBridge;

internal static class Json
{
	public static object Parse(string s)
	{
		int i = 0;
		return Val(s, ref i);
	}

	private static void Ws(string s, ref int i)
	{
		while (i < s.Length && char.IsWhiteSpace(s[i]))
		{
			i++;
		}
	}

	private static object Val(string s, ref int i)
	{
		Ws(s, ref i);
		if (i >= s.Length)
		{
			throw new Exception("json: unexpected end");
		}
		switch (s[i])
		{
		case '{':
		{
			i++;
			Dictionary<string, object> dictionary = new Dictionary<string, object>();
			Ws(s, ref i);
			if (s[i] == '}')
			{
				i++;
				return dictionary;
			}
			while (true)
			{
				Ws(s, ref i);
				string key = Str(s, ref i);
				Ws(s, ref i);
				if (s[i++] != ':')
				{
					throw new Exception("json: expected ':'");
				}
				dictionary[key] = Val(s, ref i);
				Ws(s, ref i);
				if (s[i] != ',')
				{
					break;
				}
				i++;
			}
			if (s[i] == '}')
			{
				i++;
				return dictionary;
			}
			throw new Exception("json: expected ',' or '}'");
		}
		case '[':
		{
			i++;
			List<object> list = new List<object>();
			Ws(s, ref i);
			if (s[i] == ']')
			{
				i++;
				return list;
			}
			while (true)
			{
				list.Add(Val(s, ref i));
				Ws(s, ref i);
				if (s[i] != ',')
				{
					break;
				}
				i++;
			}
			if (s[i] == ']')
			{
				i++;
				return list;
			}
			throw new Exception("json: expected ',' or ']'");
		}
		case '"':
			return Str(s, ref i);
		default:
		{
			if (s.Substring(i).StartsWith("true"))
			{
				i += 4;
				return true;
			}
			if (s.Substring(i).StartsWith("false"))
			{
				i += 5;
				return false;
			}
			if (s.Substring(i).StartsWith("null"))
			{
				i += 4;
				return null;
			}
			int num = i;
			while (i < s.Length && "+-0123456789.eE".IndexOf(s[i]) >= 0)
			{
				i++;
			}
			if (num == i)
			{
				throw new Exception("json: bad token at " + i);
			}
			return double.Parse(s.Substring(num, i - num), CultureInfo.InvariantCulture);
		}
		}
	}

	private static string Str(string s, ref int i)
	{
		if (s[i] != '"')
		{
			throw new Exception("json: expected string");
		}
		i++;
		StringBuilder stringBuilder = new StringBuilder();
		while (s[i] != '"')
		{
			char c = s[i++];
			if (c == '\\')
			{
				char c2 = s[i++];
				switch (c2)
				{
				case 'n':
					stringBuilder.Append('\n');
					break;
				case 't':
					stringBuilder.Append('\t');
					break;
				case 'r':
					stringBuilder.Append('\r');
					break;
				case 'b':
					stringBuilder.Append('\b');
					break;
				case 'f':
					stringBuilder.Append('\f');
					break;
				case 'u':
					stringBuilder.Append((char)Convert.ToInt32(s.Substring(i, 4), 16));
					i += 4;
					break;
				default:
					stringBuilder.Append(c2);
					break;
				}
			}
			else
			{
				stringBuilder.Append(c);
			}
		}
		i++;
		return stringBuilder.ToString();
	}

	public static string Q(string s)
	{
		StringBuilder stringBuilder = new StringBuilder("\"");
		string text = s ?? "";
		foreach (char c in text)
		{
			if (c == '"' || c == '\\')
			{
				stringBuilder.Append('\\').Append(c);
			}
			else if (c < ' ')
			{
				StringBuilder stringBuilder2 = stringBuilder.Append("\\u");
				int num = c;
				stringBuilder2.Append(num.ToString("x4"));
			}
			else
			{
				stringBuilder.Append(c);
			}
		}
		return stringBuilder.Append('"').ToString();
	}

	public static string N(double v)
	{
		if (double.IsNaN(v) || double.IsInfinity(v))
		{
			return "0";
		}
		return v.ToString("0.####", CultureInfo.InvariantCulture);
	}

	public static Dictionary<string, object> Obj(object o)
	{
		return o as Dictionary<string, object>;
	}

	public static double Num(Dictionary<string, object> d, string k, double def)
	{
		if (d != null && d.TryGetValue(k, out var value) && value is double)
		{
			return (double)value;
		}
		return def;
	}

	public static string Text(Dictionary<string, object> d, string k, string def)
	{
		if (d == null || !d.TryGetValue(k, out var value) || !(value is string result))
		{
			return def;
		}
		return result;
	}

	public static bool Bool(Dictionary<string, object> d, string k, bool def)
	{
		if (d != null && d.TryGetValue(k, out var value) && value is bool)
		{
			return (bool)value;
		}
		return def;
	}
}
[BepInPlugin("vidyagym.ror2.bridge", "VidyaGym RoR2 bridge", "0.1.0")]
public class Plugin : BaseUnityPlugin
{
	private class Ev
	{
		public long seq;

		public string kind;

		public long tick;

		public string payload;

		public float at;
	}

	private class ResetJob
	{
		public Dictionary<string, object> opts;

		public long seed;

		public ManualResetEventSlim done = new ManualResetEventSlim(initialState: false);

		public string error;

		public string reply;
	}

	[HarmonyPatch(typeof(Run), "BeginGameOver")]
	private static class NoGameOver
	{
		private static bool Prefix()
		{
			return false;
		}
	}

	[CompilerGenerated]
	private sealed class <>c__DisplayClass58_0
	{
		public string err;

		internal void <RunReset>b__0(string e)
		{
			err = e;
		}
	}

	[CompilerGenerated]
	private sealed class <DoReset>d__62 : IEnumerator<object>, IEnumerator, IDisposable
	{
		private int <>1__state;

		private object <>2__current;

		public ResetJob j;

		public Action<string> fail;

		public Plugin <>4__this;

		private string <survivor>5__2;

		private BodyIndex <bodyIdx>5__3;

		private DifficultyIndex <di>5__4;

		private SceneDef <want>5__5;

		private List<Dictionary<string, object>> <enemyList>5__6;

		private List<KeyValuePair<ItemIndex, int>> <itemSpec>5__7;

		private EquipmentIndex <eqi>5__8;

		private double <money>5__9;

		private float <t0>5__10;

		private CharacterMaster <master>5__11;

		object IEnumerator<object>.Current
		{
			[DebuggerHidden]
			get
			{
				return <>2__current;
			}
		}

		object IEnumerator.Current
		{
			[DebuggerHidden]
			get
			{
				return <>2__current;
			}
		}

		[DebuggerHidden]
		public <DoReset>d__62(int <>1__state)
		{
			this.<>1__state = <>1__state;
		}

		[DebuggerHidden]
		void IDisposable.Dispose()
		{
			<survivor>5__2 = null;
			<want>5__5 = null;
			<enemyList>5__6 = null;
			<itemSpec>5__7 = null;
			<master>5__11 = null;
			<>1__state = -2;
		}

		private bool MoveNext()
		{
			//IL_0695: Unknown result type (might be due to invalid IL or missing references)
			//IL_0726: Unknown result type (might be due to invalid IL or missing references)
			//IL_072c: Unknown result type (might be due to invalid IL or missing references)
			//IL_0905: Unknown result type (might be due to invalid IL or missing references)
			//IL_090b: Unknown result type (might be due to invalid IL or missing references)
			//IL_047c: Unknown result type (might be due to invalid IL or missing references)
			//IL_0481: Unknown result type (might be due to invalid IL or missing references)
			//IL_04de: Unknown result type (might be due to invalid IL or missing references)
			//IL_0147: Unknown result type (might be due to invalid IL or missing references)
			//IL_014c: Unknown result type (might be due to invalid IL or missing references)
			//IL_0152: Unknown result type (might be due to invalid IL or missing references)
			//IL_0158: Invalid comparison between Unknown and I4
			//IL_01d8: Unknown result type (might be due to invalid IL or missing references)
			//IL_0823: Unknown result type (might be due to invalid IL or missing references)
			//IL_0828: Unknown result type (might be due to invalid IL or missing references)
			//IL_082c: Unknown result type (might be due to invalid IL or missing references)
			//IL_09e6: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a06: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a0b: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a10: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a1c: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a21: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a25: Unknown result type (might be due to invalid IL or missing references)
			//IL_01e1: Unknown result type (might be due to invalid IL or missing references)
			//IL_083c: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a38: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a49: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a4e: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a56: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a59: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a5e: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a68: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a6d: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a72: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a77: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a78: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a7d: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a82: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a8e: Unknown result type (might be due to invalid IL or missing references)
			//IL_0a95: Unknown result type (might be due to invalid IL or missing references)
			//IL_03f1: Unknown result type (might be due to invalid IL or missing references)
			//IL_01ea: Unknown result type (might be due to invalid IL or missing references)
			//IL_087a: Unknown result type (might be due to invalid IL or missing references)
			//IL_040b: Unknown result type (might be due to invalid IL or missing references)
			//IL_0410: Unknown result type (might be due to invalid IL or missing references)
			//IL_0416: Unknown result type (might be due to invalid IL or missing references)
			//IL_041c: Invalid comparison between Unknown and I4
			//IL_08a7: Unknown result type (might be due to invalid IL or missing references)
			//IL_0359: Unknown result type (might be due to invalid IL or missing references)
			//IL_035e: Unknown result type (might be due to invalid IL or missing references)
			//IL_0360: Unknown result type (might be due to invalid IL or missing references)
			//IL_0363: Invalid comparison between Unknown and I4
			//IL_038e: Unknown result type (might be due to invalid IL or missing references)
			int num = <>1__state;
			Plugin plugin = <>4__this;
			bool flag;
			string why;
			string why2;
			CharacterBody val;
			Inventory inventory;
			switch (num)
			{
			default:
				return false;
			case 0:
			{
				<>1__state = -1;
				Dictionary<string, object> opts = this.j.opts;
				foreach (string key in opts.Keys)
				{
					if (!KnownOptions.Contains(key))
					{
						fail("unknown reset option: " + key);
						return false;
					}
				}
				plugin.speed = (float)Json.Num(opts, "speed", 1.0);
				if (plugin.speed <= 0f)
				{
					fail("speed must be > 0");
					return false;
				}
				plugin.directorOn = Json.Bool(opts, "director", def: false);
				string text2 = Json.Text(opts, "stage", null);
				<survivor>5__2 = Json.Text(opts, "survivor", "CommandoBody");
				plugin.wantedSurvivor = <survivor>5__2;
				string text3 = Json.Text(opts, "difficulty", "Normal");
				<bodyIdx>5__3 = BodyCatalog.FindBodyIndex(<survivor>5__2);
				if ((int)<bodyIdx>5__3 < 0)
				{
					fail("unknown survivor body: " + <survivor>5__2);
					return false;
				}
				switch (text3.ToLowerInvariant())
				{
				case "easy":
				case "drizzle":
					<di>5__4 = (DifficultyIndex)0;
					break;
				case "normal":
				case "rainstorm":
					<di>5__4 = (DifficultyIndex)1;
					break;
				case "hard":
				case "monsoon":
					<di>5__4 = (DifficultyIndex)2;
					break;
				default:
					fail("unknown difficulty: " + text3);
					return false;
				}
				<want>5__5 = null;
				if (text2 != null)
				{
					<want>5__5 = SceneCatalog.GetSceneDefFromSceneName(text2);
					if ((Object)(object)<want>5__5 == (Object)null)
					{
						fail("unknown stage: " + text2);
						return false;
					}
				}
				<enemyList>5__6 = new List<Dictionary<string, object>>();
				if (opts.TryGetValue("enemies", out var value) && value is List<object> list)
				{
					foreach (object item in list)
					{
						Dictionary<string, object> dictionary = Json.Obj(item);
						if (dictionary == null)
						{
							fail("enemies must be objects");
							return false;
						}
						string text4 = Json.Text(dictionary, "master", "");
						if ((Object)(object)MasterCatalog.FindMasterPrefab(text4) == (Object)null)
						{
							fail("unknown enemy master: " + text4);
							return false;
						}
						<enemyList>5__6.Add(dictionary);
					}
				}
				<itemSpec>5__7 = new List<KeyValuePair<ItemIndex, int>>();
				if (opts.TryGetValue("items", out var value2) && Json.Obj(value2) != null)
				{
					foreach (KeyValuePair<string, object> item2 in Json.Obj(value2))
					{
						ItemIndex val5 = ItemCatalog.FindItemIndex(item2.Key);
						if ((int)val5 < 0)
						{
							fail("unknown item: " + item2.Key);
							return false;
						}
						<itemSpec>5__7.Add(new KeyValuePair<ItemIndex, int>(val5, (int)((item2.Value is double num7) ? num7 : 1.0)));
					}
				}
				string text5 = Json.Text(opts, "equipment", null);
				<eqi>5__8 = (EquipmentIndex)(-1);
				if (text5 != null && text5 != "")
				{
					<eqi>5__8 = EquipmentCatalog.FindEquipmentIndex(text5);
					if ((int)<eqi>5__8 < 0)
					{
						fail("unknown equipment: " + text5);
						return false;
					}
				}
				<money>5__9 = Json.Num(opts, "money", 0.0);
				<t0>5__10 = Time.realtimeSinceStartup;
				goto IL_04b2;
			}
			case 1:
				<>1__state = -1;
				goto IL_04b2;
			case 2:
				<>1__state = -1;
				goto IL_0593;
			case 3:
				<>1__state = -1;
				goto IL_0593;
			case 4:
				<>1__state = -1;
				goto IL_0620;
			case 5:
			{
				<>1__state = -1;
				GameObject bodyPrefab = BodyCatalog.GetBodyPrefab(<bodyIdx>5__3);
				try
				{
					typeof(CharacterMaster).GetField("preventRespawnUntilNextStageServer", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)?.SetValue(<master>5__11, false);
				}
				catch
				{
				}
				<master>5__11.bodyPrefab = bodyPrefab;
				if ((Object)(object)<master>5__11.GetBody() != (Object)null)
				{
					<master>5__11.DestroyBody();
				}
				<>2__current = plugin.Wait(0.3f);
				<>1__state = 6;
				return true;
			}
			case 6:
				<>1__state = -1;
				<master>5__11.Respawn(plugin.stageSpawn, plugin.stageSpawnRot, false);
				<t0>5__10 = Time.realtimeSinceStartup;
				goto IL_075c;
			case 7:
				<>1__state = -1;
				goto IL_075c;
			case 8:
			{
				<>1__state = -1;
				val = plugin.PlayerBody();
				val.healthComponent.HealFraction(1f, default(ProcChainMask));
				Random random = new Random((int)(this.j.seed & 0x7FFFFFFF));
				RaycastHit val4 = default(RaycastHit);
				foreach (Dictionary<string, object> item3 in <enemyList>5__6)
				{
					string text = Json.Text(item3, "master", "");
					int num2 = (int)Json.Num(item3, "count", 1.0);
					double num3 = Json.Num(item3, "min_dist", 12.0);
					double num4 = Json.Num(item3, "max_dist", 25.0);
					GameObject masterPrefab = MasterCatalog.FindMasterPrefab(text);
					for (int i = 0; i < num2; i++)
					{
						CharacterMaster val2 = null;
						for (int j = 0; j < 30; j++)
						{
							if (!((Object)(object)val2 == (Object)null))
							{
								break;
							}
							double num5 = random.NextDouble() * Math.PI * 2.0;
							double num6 = num3 + random.NextDouble() * (num4 - num3);
							Vector3 val3 = plugin.stageSpawn + new Vector3((float)(Math.Sin(num5) * num6), 40f, (float)(Math.Cos(num5) * num6));
							Vector3 down = Vector3.down;
							LayerIndex world = LayerIndex.world;
							if (Physics.Raycast(val3, down, ref val4, 90f, LayerMask.op_Implicit(((LayerIndex)(ref world)).mask)) && !(((RaycastHit)(ref val4)).normal.y < 0.8f))
							{
								val2 = new MasterSummon
								{
									masterPrefab = masterPrefab,
									position = ((RaycastHit)(ref val4)).point + Vector3.up * 0.6f,
									rotation = Quaternion.identity,
									teamIndexOverride = (TeamIndex)2,
									ignoreTeamMemberLimit = true,
									summonerBodyObject = null
								}.Perform();
							}
						}
						if ((Object)(object)val2 == (Object)null)
						{
							fail("could not place enemy " + text);
							return false;
						}
						plugin.spawned.Add(val2);
					}
				}
				<t0>5__10 = Time.realtimeSinceStartup;
				goto IL_0b27;
			}
			case 9:
				<>1__state = -1;
				goto IL_0b27;
			case 10:
				{
					<>1__state = -1;
					return false;
				}
				IL_0b27:
				flag = true;
				foreach (CharacterMaster item4 in plugin.spawned)
				{
					if ((Object)(object)item4 == (Object)null || (Object)(object)item4.GetBody() == (Object)null)
					{
						flag = false;
					}
				}
				if (!flag || !plugin.PlayableNow(out why))
				{
					if (Time.realtimeSinceStartup - <t0>5__10 > 20f)
					{
						fail("start state not playable: " + (plugin.PlayableNow(out why) ? "enemy bodies missing" : why));
						return false;
					}
					<>2__current = null;
					<>1__state = 9;
					return true;
				}
				<>2__current = plugin.Wait(0.5f);
				<>1__state = 10;
				return true;
				IL_0593:
				if (!(SceneName() == <want>5__5.cachedName) || !plugin.PlayableNow(out why2))
				{
					if (Time.realtimeSinceStartup - <t0>5__10 > 80f)
					{
						fail("stage load timed out: " + SceneName());
						return false;
					}
					<>2__current = null;
					<>1__state = 3;
					return true;
				}
				goto IL_05fc;
				IL_0620:
				if (!plugin.stageLocked && Time.realtimeSinceStartup - <t0>5__10 < 30f)
				{
					<>2__current = null;
					<>1__state = 4;
					return true;
				}
				if (!plugin.stageLocked)
				{
					fail("stage spawn never settled");
					return false;
				}
				<master>5__11 = plugin.PlayerMaster();
				TeamComponent.KillAllMembers((TeamIndex)2, true);
				plugin.spawned.Clear();
				<>2__current = plugin.Wait(0.3f);
				<>1__state = 5;
				return true;
				IL_04b2:
				if ((Object)(object)Run.instance == (Object)null || (Object)(object)plugin.PlayerMaster() == (Object)null)
				{
					if (Time.realtimeSinceStartup - <t0>5__10 > 90f)
					{
						Action<string> action = fail;
						Scene activeScene = SceneManager.GetActiveScene();
						action("no run to reset in (still in menu: " + ((Scene)(ref activeScene)).name + ")");
						return false;
					}
					<>2__current = null;
					<>1__state = 1;
					return true;
				}
				Time.timeScale = plugin.speed;
				Run.instance.selectedDifficulty = <di>5__4;
				if ((Object)(object)<want>5__5 != (Object)null && SceneName() != <want>5__5.cachedName)
				{
					((BaseUnityPlugin)plugin).Logger.LogInfo((object)("reset: advancing stage -> " + <want>5__5.cachedName));
					plugin.stageSpawnScene = null;
					plugin.stageSpawnT = -1f;
					plugin.stageLocked = false;
					plugin.spawned.Clear();
					Run.instance.AdvanceStage(<want>5__5);
					<t0>5__10 = Time.realtimeSinceStartup;
					<>2__current = plugin.Wait(1f);
					<>1__state = 2;
					return true;
				}
				goto IL_05fc;
				IL_05fc:
				<t0>5__10 = Time.realtimeSinceStartup;
				goto IL_0620;
				IL_075c:
				if (((Object)(object)plugin.PlayerBody() == (Object)null || !plugin.PlayerBody().healthComponent.alive) && Time.realtimeSinceStartup - <t0>5__10 < 15f)
				{
					<>2__current = null;
					<>1__state = 7;
					return true;
				}
				val = plugin.PlayerBody();
				if ((Object)(object)val == (Object)null)
				{
					fail("player body did not respawn");
					return false;
				}
				if (((Object)val).name.Replace("(Clone)", "") != <survivor>5__2)
				{
					fail("spawned body " + ((Object)val).name + " != " + <survivor>5__2);
					return false;
				}
				inventory = <master>5__11.inventory;
				foreach (ItemIndex item5 in new List<ItemIndex>(inventory.itemAcquisitionOrder))
				{
					int itemCount = inventory.GetItemCount(item5);
					if (itemCount > 0)
					{
						inventory.RemoveItem(item5, itemCount);
					}
				}
				foreach (KeyValuePair<ItemIndex, int> item6 in <itemSpec>5__7)
				{
					inventory.GiveItem(item6.Key, item6.Value);
				}
				inventory.SetEquipmentIndex(<eqi>5__8);
				<master>5__11.money = (uint)Mathf.Max(0f, (float)<money>5__9);
				<>2__current = plugin.Wait(0.2f);
				<>1__state = 8;
				return true;
			}
		}

		bool IEnumerator.MoveNext()
		{
			//ILSpy generated this explicit interface implementation from .override directive in MoveNext
			return this.MoveNext();
		}

		[DebuggerHidden]
		void IEnumerator.Reset()
		{
			throw new NotSupportedException();
		}
	}

	[CompilerGenerated]
	private sealed class <RunReset>d__58 : IEnumerator<object>, IEnumerator, IDisposable
	{
		private int <>1__state;

		private object <>2__current;

		public Plugin <>4__this;

		public ResetJob j;

		private <>c__DisplayClass58_0 <>8__1;

		private IEnumerator <it>5__2;

		object IEnumerator<object>.Current
		{
			[DebuggerHidden]
			get
			{
				return <>2__current;
			}
		}

		object IEnumerator.Current
		{
			[DebuggerHidden]
			get
			{
				return <>2__current;
			}
		}

		[DebuggerHidden]
		public <RunReset>d__58(int <>1__state)
		{
			this.<>1__state = <>1__state;
		}

		[DebuggerHidden]
		void IDisposable.Dispose()
		{
			<>8__1 = null;
			<it>5__2 = null;
			<>1__state = -2;
		}

		private bool MoveNext()
		{
			int num = <>1__state;
			Plugin plugin = <>4__this;
			if (num != 0)
			{
				if (num != 1)
				{
					return false;
				}
				<>1__state = -1;
			}
			else
			{
				<>1__state = -1;
				<>8__1 = new <>c__DisplayClass58_0();
				plugin.resetting = true;
				<>8__1.err = null;
				<it>5__2 = plugin.DoReset(j, delegate(string e)
				{
					<>8__1.err = e;
				});
			}
			bool flag;
			try
			{
				flag = <it>5__2.MoveNext();
			}
			catch (Exception ex)
			{
				<>8__1.err = "reset exception: " + ex;
				goto IL_00bc;
			}
			if (flag)
			{
				<>2__current = <it>5__2.Current;
				<>1__state = 1;
				return true;
			}
			goto IL_00bc;
			IL_00bc:
			if (<>8__1.err == null)
			{
				lock (plugin.L)
				{
					plugin.epoch++;
					plugin.events.Clear();
					plugin.evSeq = 0L;
					plugin.appliedSeq = -1L;
					plugin.pendingSeq = -1L;
					plugin.tick = 0L;
				}
				plugin.kills = 0;
				plugin.deaths = 0;
				plugin.pickups = 0;
				plugin.dmgDealt = 0.0;
				plugin.dmgTaken = 0.0;
				plugin.epochStart = Time.time;
				CharacterBody val = plugin.PlayerBody();
				plugin.lastItemCount = ((Object.op_Implicit((Object)(object)val) && Object.op_Implicit((Object)(object)val.inventory)) ? TotalItems(val.inventory) : 0);
				plugin.Snapshot();
				lock (plugin.L)
				{
					j.reply = "{\"epoch\":" + plugin.epoch + ",\"tick\":0,\"fingerprint\":" + Json.Q(plugin.Fingerprint(j.opts)) + ",\"state\":" + plugin.stateJson + ",\"info\":{\"built\":" + plugin.Echo(j.opts) + ",\"privileged\":" + plugin.privJson + "}}";
				}
			}
			else
			{
				j.error = <>8__1.err;
			}
			plugin.resetting = false;
			j.done.Set();
			return false;
		}

		bool IEnumerator.MoveNext()
		{
			//ILSpy generated this explicit interface implementation from .override directive in MoveNext
			return this.MoveNext();
		}

		[DebuggerHidden]
		void IEnumerator.Reset()
		{
			throw new NotSupportedException();
		}
	}

	[CompilerGenerated]
	private sealed class <Wait>d__57 : IEnumerator<object>, IEnumerator, IDisposable
	{
		private int <>1__state;

		private object <>2__current;

		public float s;

		private float <t>5__2;

		object IEnumerator<object>.Current
		{
			[DebuggerHidden]
			get
			{
				return <>2__current;
			}
		}

		object IEnumerator.Current
		{
			[DebuggerHidden]
			get
			{
				return <>2__current;
			}
		}

		[DebuggerHidden]
		public <Wait>d__57(int <>1__state)
		{
			this.<>1__state = <>1__state;
		}

		[DebuggerHidden]
		void IDisposable.Dispose()
		{
			<>1__state = -2;
		}

		private bool MoveNext()
		{
			switch (<>1__state)
			{
			default:
				return false;
			case 0:
				<>1__state = -1;
				<t>5__2 = Time.realtimeSinceStartup;
				break;
			case 1:
				<>1__state = -1;
				break;
			}
			if (Time.realtimeSinceStartup - <t>5__2 < s)
			{
				<>2__current = null;
				<>1__state = 1;
				return true;
			}
			return false;
		}

		bool IEnumerator.MoveNext()
		{
			//ILSpy generated this explicit interface implementation from .override directive in MoveNext
			return this.MoveNext();
		}

		[DebuggerHidden]
		void IEnumerator.Reset()
		{
			throw new NotSupportedException();
		}
	}

	internal static Plugin I;

	private const string Version = "0.1.0";

	private static readonly HashSet<string> KnownOptions = new HashSet<string> { "stage", "survivor", "difficulty", "enemies", "items", "equipment", "money", "director", "speed" };

	private readonly object L = new object();

	private string snapshotJson;

	private string stateJson = "{}";

	private string privJson = "{}";

	private long tick;

	private long epoch;

	private long appliedSeq = -1L;

	private long pendingSeq = -1L;

	private bool listening;

	private readonly List<Ev> events = new List<Ev>();

	private long evSeq;

	private ResetJob job;

	private readonly object jobLock = new object();

	private float speed = 1f;

	private bool directorOn;

	private int scenePhase;

	private string curScene = "";

	private float sceneSince;

	private float lobbyEntered = -1f;

	private float lastBootCmd = -100f;

	private bool resetting;

	private bool bootPlayable;

	private Vector3 stageSpawn;

	private Quaternion stageSpawnRot = Quaternion.identity;

	private string stageSpawnScene;

	private float stageSpawnT = -1f;

	private bool stageLocked;

	private float epochStart;

	private int kills;

	private int deaths;

	private int pickups;

	private double dmgDealt;

	private double dmgTaken;

	private int lastItemCount;

	private readonly List<CharacterMaster> spawned = new List<CharacterMaster>();

	private string wantedSurvivor = "CommandoBody";

	private int frames;

	private float frameDt = 0.016f;

	private void Awake()
	{
		//IL_001b: Unknown result type (might be due to invalid IL or missing references)
		I = this;
		((BaseUnityPlugin)this).Logger.LogInfo((object)"VidyaBridge loading");
		try
		{
			new Harmony("vidyagym.ror2.bridge").PatchAll(typeof(Plugin).Assembly);
		}
		catch (Exception ex)
		{
			((BaseUnityPlugin)this).Logger.LogError((object)("harmony: " + ex));
		}
		GlobalEventManager.onCharacterDeathGlobal += OnDeath;
		GlobalEventManager.onServerDamageDealt += OnDamage;
		SceneManager.sceneLoaded += delegate(Scene s, LoadSceneMode m)
		{
			curScene = ((Scene)(ref s)).name;
			sceneSince = Time.unscaledTime;
			((BaseUnityPlugin)this).Logger.LogInfo((object)("scene loaded: " + ((Scene)(ref s)).name));
		};
	}

	private void AddEvent(string kind, string payloadJson)
	{
		lock (L)
		{
			if (listening && !resetting)
			{
				events.Add(new Ev
				{
					seq = ++evSeq,
					kind = kind,
					tick = tick,
					payload = payloadJson,
					at = Time.realtimeSinceStartup
				});
				if (events.Count > 2000)
				{
					events.RemoveRange(0, 500);
				}
			}
		}
	}

	private static bool IsPlayer(CharacterBody b)
	{
		if ((Object)(object)b != (Object)null)
		{
			return b.isPlayerControlled;
		}
		return false;
	}

	private void OnDeath(DamageReport r)
	{
		try
		{
			CharacterBody victimBody = r.victimBody;
			if (!((Object)(object)victimBody == (Object)null))
			{
				if (IsPlayer(victimBody))
				{
					deaths++;
					AddEvent("death", "{\"killer\":" + Json.Q(Object.op_Implicit((Object)(object)r.attackerBody) ? r.attackerBody.GetDisplayName() : "") + "}");
				}
				else if (IsPlayer(r.attackerBody) || ((Object)(object)r.attackerMaster != (Object)null && (Object)(object)r.attackerMaster.playerCharacterMasterController != (Object)null))
				{
					kills++;
					AddEvent("kill", "{\"enemy\":" + Json.Q(((Object)victimBody).name.Replace("(Clone)", "")) + "}");
				}
				else
				{
					AddEvent("enemy_death", "{\"enemy\":" + Json.Q(((Object)victimBody).name.Replace("(Clone)", "")) + "}");
				}
			}
		}
		catch (Exception ex)
		{
			((BaseUnityPlugin)this).Logger.LogWarning((object)("OnDeath: " + ex.Message));
		}
	}

	private void OnDamage(DamageReport r)
	{
		try
		{
			if (!((Object)(object)r.victimBody == (Object)null))
			{
				if (IsPlayer(r.victimBody))
				{
					dmgTaken += r.damageDealt;
					AddEvent("damage_taken", "{\"amount\":" + Json.N(r.damageDealt) + "}");
				}
				else if (IsPlayer(r.attackerBody))
				{
					dmgDealt += r.damageDealt;
					AddEvent("damage", "{\"amount\":" + Json.N(r.damageDealt) + ",\"enemy\":" + Json.Q(((Object)r.victimBody).name.Replace("(Clone)", "")) + "}");
				}
			}
		}
		catch (Exception ex)
		{
			((BaseUnityPlugin)this).Logger.LogWarning((object)("OnDamage: " + ex.Message));
		}
	}

	private CharacterMaster PlayerMaster()
	{
		ReadOnlyCollection<PlayerCharacterMasterController> instances = PlayerCharacterMasterController.instances;
		for (int i = 0; i < instances.Count; i++)
		{
			if ((Object)(object)instances[i] != (Object)null && (Object)(object)instances[i].master != (Object)null)
			{
				return instances[i].master;
			}
		}
		return null;
	}

	private CharacterBody PlayerBody()
	{
		CharacterMaster val = PlayerMaster();
		if (!Object.op_Implicit((Object)(object)val))
		{
			return null;
		}
		return val.GetBody();
	}

	private static string SceneName()
	{
		//IL_000f: Unknown result type (might be due to invalid IL or missing references)
		//IL_0014: Unknown result type (might be due to invalid IL or missing references)
		SceneDef sceneDefForCurrentScene = SceneCatalog.GetSceneDefForCurrentScene();
		if (!((Object)(object)sceneDefForCurrentScene != (Object)null))
		{
			Scene activeScene = SceneManager.GetActiveScene();
			return ((Scene)(ref activeScene)).name;
		}
		return sceneDefForCurrentScene.cachedName;
	}

	private void Update()
	{
		frames++;
		frameDt = Mathf.Lerp(frameDt, Time.unscaledDeltaTime, 0.1f);
		try
		{
			lock (L)
			{
				appliedSeq = pendingSeq;
			}
			if ((Object)(object)Run.instance != (Object)null)
			{
				Time.timeScale = speed;
			}
			if ((Object)(object)Run.instance != (Object)null && !directorOn)
			{
				foreach (CombatDirector instances in CombatDirector.instancesList)
				{
					if ((Object)(object)instances != (Object)null && ((Behaviour)instances).enabled)
					{
						((Behaviour)instances).enabled = false;
					}
				}
			}
			if ((Object)(object)Run.instance == (Object)null)
			{
				Boot();
			}
			else
			{
				TrackStageSpawn();
			}
			JobPump();
			Snapshot();
			if (!listening && (Object)(object)Run.instance != (Object)null && bootPlayable)
			{
				StartListener();
			}
		}
		catch (Exception ex)
		{
			((BaseUnityPlugin)this).Logger.LogError((object)("Update: " + ex));
		}
	}

	private void Boot()
	{
		//IL_000a: Unknown result type (might be due to invalid IL or missing references)
		//IL_000f: Unknown result type (might be due to invalid IL or missing references)
		//IL_0192: Unknown result type (might be due to invalid IL or missing references)
		//IL_0197: Unknown result type (might be due to invalid IL or missing references)
		//IL_0198: Unknown result type (might be due to invalid IL or missing references)
		Time.timeScale = 1f;
		Scene activeScene = SceneManager.GetActiveScene();
		string name = ((Scene)(ref activeScene)).name;
		if (name != curScene)
		{
			curScene = name;
			sceneSince = Time.unscaledTime;
		}
		float num = Time.unscaledTime - sceneSince;
		if (Time.unscaledTime - lastBootCmd < 1.5f)
		{
			return;
		}
		switch (name)
		{
		case "splash":
		case "intro":
		case "logbook":
			if (num > 0.5f)
			{
				lastBootCmd = Time.unscaledTime;
				((BaseUnityPlugin)this).Logger.LogInfo((object)("skipping " + name));
				SceneManager.LoadScene("title");
			}
			break;
		case "title":
			if (!(num < 3f) && !((Object)(object)Console.instance == (Object)null) && LocalUserManager.GetFirstLocalUser() != null)
			{
				lastBootCmd = Time.unscaledTime;
				((BaseUnityPlugin)this).Logger.LogInfo((object)"title: starting singleplayer run via console");
				Console.instance.SubmitCmd((NetworkUser)null, "transition_command \"gamemode ClassicRun; host 0;\"", false);
			}
			break;
		case "lobby":
			if (lobbyEntered < 0f || sceneSince > lobbyEntered + 0.01f)
			{
				lobbyEntered = sceneSince;
			}
			if (!((Object)(object)PreGameController.instance == (Object)null) && NetworkUser.readOnlyLocalPlayersList.Count != 0 && !(Time.unscaledTime - lobbyEntered < 2f))
			{
				lastBootCmd = Time.unscaledTime;
				NetworkUser obj = NetworkUser.readOnlyLocalPlayersList[0];
				BodyIndex val = BodyCatalog.FindBodyIndex(wantedSurvivor);
				obj.CallCmdSetBodyPreference(val);
				((BaseUnityPlugin)this).Logger.LogInfo((object)("lobby: StartLaunch with " + wantedSurvivor));
				PreGameController.instance.StartLaunch();
			}
			break;
		}
	}

	private void TrackStageSpawn()
	{
		//IL_008d: Unknown result type (might be due to invalid IL or missing references)
		//IL_0092: Unknown result type (might be due to invalid IL or missing references)
		//IL_0097: Unknown result type (might be due to invalid IL or missing references)
		//IL_009c: Unknown result type (might be due to invalid IL or missing references)
		//IL_009f: Unknown result type (might be due to invalid IL or missing references)
		//IL_00a4: Unknown result type (might be due to invalid IL or missing references)
		//IL_00bf: Unknown result type (might be due to invalid IL or missing references)
		//IL_00b8: Unknown result type (might be due to invalid IL or missing references)
		//IL_00c0: Unknown result type (might be due to invalid IL or missing references)
		//IL_00c5: Unknown result type (might be due to invalid IL or missing references)
		//IL_00f6: Unknown result type (might be due to invalid IL or missing references)
		//IL_00fb: Unknown result type (might be due to invalid IL or missing references)
		string text = SceneName();
		if (stageSpawnScene != text)
		{
			stageSpawnScene = text;
			stageSpawnT = -1f;
			stageLocked = false;
		}
		if (stageLocked)
		{
			return;
		}
		CharacterBody val = PlayerBody();
		if (!((Object)(object)val == (Object)null) && val.healthComponent.alive && !((Object)(object)val.characterMotor == (Object)null) && val.characterMotor.isGrounded)
		{
			if (stageSpawnT < 0f)
			{
				stageSpawnT = Time.unscaledTime;
			}
			Vector3 val2 = Vector3.ProjectOnPlane(val.inputBank.aimDirection, Vector3.up);
			stageSpawn = val.footPosition;
			stageSpawnRot = Quaternion.LookRotation((((Vector3)(ref val2)).sqrMagnitude > 0.01f) ? val2 : Vector3.forward);
			if (Time.unscaledTime - stageSpawnT > 1f)
			{
				stageLocked = true;
				ManualLogSource logger = ((BaseUnityPlugin)this).Logger;
				Vector3 val3 = stageSpawn;
				logger.LogInfo((object)("stage spawn for " + text + " = " + ((object)(Vector3)(ref val3)).ToString()));
			}
		}
	}

	private bool PlayableNow(out string why)
	{
		why = "";
		if ((Object)(object)Run.instance == (Object)null)
		{
			why = "no run";
			return false;
		}
		CharacterBody val = PlayerBody();
		if ((Object)(object)val == (Object)null)
		{
			why = "no body";
			return false;
		}
		if (!val.healthComponent.alive)
		{
			why = "dead";
			return false;
		}
		if ((Object)(object)val.characterMotor != (Object)null && !val.characterMotor.isGrounded && !val.characterMotor.isFlying)
		{
			why = "airborne";
			return false;
		}
		if (stageSpawnScene != SceneName() || !stageLocked)
		{
			why = "stage spawn not locked";
			return false;
		}
		return true;
	}

	private void JobPump()
	{
		if (!listening && (Object)(object)Run.instance != (Object)null && !bootPlayable && PlayableNow(out var _))
		{
			bootPlayable = true;
			((BaseUnityPlugin)this).Logger.LogInfo((object)"boot: world live");
		}
		ResetJob resetJob;
		lock (jobLock)
		{
			resetJob = job;
			job = null;
		}
		if (resetJob != null)
		{
			((MonoBehaviour)this).StartCoroutine(RunReset(resetJob));
		}
	}

	[IteratorStateMachine(typeof(<Wait>d__57))]
	private IEnumerator Wait(float s)
	{
		//yield-return decompiler failed: Unexpected instruction in Iterator.Dispose()
		return new <Wait>d__57(0)
		{
			s = s
		};
	}

	[IteratorStateMachine(typeof(<RunReset>d__58))]
	private IEnumerator RunReset(ResetJob j)
	{
		//yield-return decompiler failed: Unexpected instruction in Iterator.Dispose()
		return new <RunReset>d__58(0)
		{
			<>4__this = this,
			j = j
		};
	}

	private string Fingerprint(Dictionary<string, object> o)
	{
		//IL_002f: Unknown result type (might be due to invalid IL or missing references)
		StringBuilder stringBuilder = new StringBuilder();
		stringBuilder.Append(SceneName()).Append('|').Append(wantedSurvivor)
			.Append('|')
			.Append(Run.instance.selectedDifficulty)
			.Append('|')
			.Append(spawned.Count)
			.Append('|');
		CharacterBody val = PlayerBody();
		if (Object.op_Implicit((Object)(object)val))
		{
			stringBuilder.Append(Object.op_Implicit((Object)(object)val.inventory) ? TotalItems(val.inventory) : 0).Append('|').Append((int)val.maxHealth);
		}
		stringBuilder.Append('|').Append(speed).Append('|')
			.Append(directorOn);
		return ((uint)stringBuilder.ToString().GetHashCode()).ToString("x8");
	}

	private string Echo(Dictionary<string, object> o)
	{
		StringBuilder stringBuilder = new StringBuilder("{");
		bool flag = true;
		foreach (KeyValuePair<string, object> item in o)
		{
			if (!flag)
			{
				stringBuilder.Append(',');
			}
			flag = false;
			stringBuilder.Append(Json.Q(item.Key)).Append(':').Append(ToJson(item.Value));
		}
		stringBuilder.Append(",\"applied_stage\":" + Json.Q(SceneName()) + ",\"applied_survivor\":" + Json.Q(wantedSurvivor) + ",\"enemies_spawned\":" + spawned.Count + "}");
		return stringBuilder.ToString();
	}

	private static string ToJson(object v)
	{
		if (v == null)
		{
			return "null";
		}
		if (v is string s)
		{
			return Json.Q(s);
		}
		if (v is bool)
		{
			if (!(bool)v)
			{
				return "false";
			}
			return "true";
		}
		if (v is double v2)
		{
			return Json.N(v2);
		}
		if (v is List<object> list)
		{
			StringBuilder stringBuilder = new StringBuilder("[");
			for (int i = 0; i < list.Count; i++)
			{
				if (i > 0)
				{
					stringBuilder.Append(',');
				}
				stringBuilder.Append(ToJson(list[i]));
			}
			return stringBuilder.Append(']').ToString();
		}
		if (v is Dictionary<string, object> dictionary)
		{
			StringBuilder stringBuilder2 = new StringBuilder("{");
			bool flag = true;
			foreach (KeyValuePair<string, object> item in dictionary)
			{
				if (!flag)
				{
					stringBuilder2.Append(',');
				}
				flag = false;
				stringBuilder2.Append(Json.Q(item.Key)).Append(':').Append(ToJson(item.Value));
			}
			return stringBuilder2.Append('}').ToString();
		}
		return "null";
	}

	[IteratorStateMachine(typeof(<DoReset>d__62))]
	private IEnumerator DoReset(ResetJob j, Action<string> fail)
	{
		//yield-return decompiler failed: Unexpected instruction in Iterator.Dispose()
		return new <DoReset>d__62(0)
		{
			<>4__this = this,
			j = j,
			fail = fail
		};
	}

	private static int TotalItems(Inventory inv)
	{
		//IL_0012: Unknown result type (might be due to invalid IL or missing references)
		//IL_0017: Unknown result type (might be due to invalid IL or missing references)
		//IL_001a: Unknown result type (might be due to invalid IL or missing references)
		int num = 0;
		foreach (ItemIndex item in inv.itemAcquisitionOrder)
		{
			num += inv.GetItemCount(item);
		}
		return num;
	}

	private static double Wrap180(double a)
	{
		while (a > 180.0)
		{
			a -= 360.0;
		}
		while (a <= -180.0)
		{
			a += 360.0;
		}
		return a;
	}

	private void Snapshot()
	{
		//IL_003a: Unknown result type (might be due to invalid IL or missing references)
		//IL_003f: Unknown result type (might be due to invalid IL or missing references)
		//IL_00a5: Unknown result type (might be due to invalid IL or missing references)
		//IL_00aa: Unknown result type (might be due to invalid IL or missing references)
		//IL_00b2: Unknown result type (might be due to invalid IL or missing references)
		//IL_00b7: Unknown result type (might be due to invalid IL or missing references)
		//IL_00b9: Unknown result type (might be due to invalid IL or missing references)
		//IL_00c3: Unknown result type (might be due to invalid IL or missing references)
		//IL_00cd: Unknown result type (might be due to invalid IL or missing references)
		//IL_00d7: Unknown result type (might be due to invalid IL or missing references)
		//IL_00df: Unknown result type (might be due to invalid IL or missing references)
		//IL_00f8: Unknown result type (might be due to invalid IL or missing references)
		//IL_013a: Unknown result type (might be due to invalid IL or missing references)
		//IL_012d: Unknown result type (might be due to invalid IL or missing references)
		//IL_013f: Unknown result type (might be due to invalid IL or missing references)
		//IL_0456: Unknown result type (might be due to invalid IL or missing references)
		//IL_0472: Unknown result type (might be due to invalid IL or missing references)
		//IL_048e: Unknown result type (might be due to invalid IL or missing references)
		//IL_04d6: Unknown result type (might be due to invalid IL or missing references)
		//IL_04f2: Unknown result type (might be due to invalid IL or missing references)
		//IL_050e: Unknown result type (might be due to invalid IL or missing references)
		//IL_021c: Unknown result type (might be due to invalid IL or missing references)
		//IL_0222: Invalid comparison between Unknown and I4
		//IL_0252: Unknown result type (might be due to invalid IL or missing references)
		//IL_0258: Unknown result type (might be due to invalid IL or missing references)
		//IL_025d: Unknown result type (might be due to invalid IL or missing references)
		//IL_0262: Unknown result type (might be due to invalid IL or missing references)
		//IL_06d4: Unknown result type (might be due to invalid IL or missing references)
		//IL_06de: Expected I4, but got Unknown
		//IL_0278: Unknown result type (might be due to invalid IL or missing references)
		//IL_0280: Unknown result type (might be due to invalid IL or missing references)
		//IL_0299: Unknown result type (might be due to invalid IL or missing references)
		//IL_0315: Unknown result type (might be due to invalid IL or missing references)
		//IL_0331: Unknown result type (might be due to invalid IL or missing references)
		//IL_034d: Unknown result type (might be due to invalid IL or missing references)
		StringBuilder stringBuilder = new StringBuilder("{");
		StringBuilder stringBuilder2 = new StringBuilder("{");
		CharacterBody val = (((Object)(object)Run.instance != (Object)null) ? PlayerBody() : null);
		string text;
		if (!((Object)(object)Run.instance != (Object)null))
		{
			Scene activeScene = SceneManager.GetActiveScene();
			text = ((Scene)(ref activeScene)).name;
		}
		else
		{
			text = SceneName();
		}
		string s = text;
		bool flag = (Object)(object)val != (Object)null && (Object)(object)val.healthComponent != (Object)null && val.healthComponent.alive;
		double num = 0.0;
		double num2 = 0.0;
		double num3 = 1.0;
		if ((Object)(object)val != (Object)null)
		{
			Vector3 corePosition = val.corePosition;
			Vector3 aimDirection = val.inputBank.aimDirection;
			num = aimDirection.x;
			num2 = aimDirection.y;
			num3 = aimDirection.z;
			double num4 = Math.Atan2(aimDirection.x, aimDirection.z) * 57.29578;
			double num5 = Math.Asin(Mathf.Clamp(aimDirection.y, -1f, 1f)) * 57.29578;
			Vector3 val2 = (Object.op_Implicit((Object)(object)val.characterMotor) ? val.characterMotor.velocity : Vector3.zero);
			HealthComponent healthComponent = val.healthComponent;
			Inventory inventory = val.inventory;
			int num6 = (Object.op_Implicit((Object)(object)inventory) ? TotalItems(inventory) : 0);
			if (num6 > lastItemCount)
			{
				pickups += num6 - lastItemCount;
				AddEvent("pickup", "{\"count\":" + (num6 - lastItemCount) + "}");
			}
			lastItemCount = num6;
			int num7 = 0;
			double num8 = 999.0;
			List<KeyValuePair<double, string>> list = new List<KeyValuePair<double, string>>();
			foreach (CharacterBody readOnlyInstances in CharacterBody.readOnlyInstancesList)
			{
				if (!((Object)(object)readOnlyInstances == (Object)null) && !((Object)(object)readOnlyInstances == (Object)(object)val) && !((Object)(object)readOnlyInstances.teamComponent == (Object)null) && (int)readOnlyInstances.teamComponent.teamIndex == 2 && !((Object)(object)readOnlyInstances.healthComponent == (Object)null) && readOnlyInstances.healthComponent.alive)
				{
					num7++;
					Vector3 val3 = readOnlyInstances.corePosition - val.corePosition;
					double num9 = ((Vector3)(ref val3)).magnitude;
					if (num9 < num8)
					{
						num8 = num9;
					}
					double num10 = Math.Atan2(val3.x, val3.z) * 57.29578;
					double num11 = Math.Asin(Mathf.Clamp(val3.y / (float)Math.Max(num9, 0.0001), -1f, 1f)) * 57.29578;
					StringBuilder stringBuilder3 = new StringBuilder("{");
					stringBuilder3.Append("\"name\":").Append(Json.Q(((Object)readOnlyInstances).name.Replace("(Clone)", ""))).Append(",\"dx\":")
						.Append(Json.N(val3.x))
						.Append(",\"dy\":")
						.Append(Json.N(val3.y))
						.Append(",\"dz\":")
						.Append(Json.N(val3.z))
						.Append(",\"dist\":")
						.Append(Json.N(num9))
						.Append(",\"rel_yaw\":")
						.Append(Json.N(Wrap180(num10 - num4)))
						.Append(",\"rel_pitch\":")
						.Append(Json.N(num11 - num5))
						.Append(",\"hp\":")
						.Append(Json.N(readOnlyInstances.healthComponent.combinedHealth))
						.Append(",\"max_hp\":")
						.Append(Json.N(readOnlyInstances.healthComponent.fullCombinedHealth))
						.Append('}');
					list.Add(new KeyValuePair<double, string>(num9, stringBuilder3.ToString()));
				}
			}
			list.Sort((KeyValuePair<double, string> x, KeyValuePair<double, string> y) => x.Key.CompareTo(y.Key));
			stringBuilder.Append("\"x\":").Append(Json.N(corePosition.x)).Append(",\"y\":")
				.Append(Json.N(corePosition.y))
				.Append(",\"z\":")
				.Append(Json.N(corePosition.z))
				.Append(",\"yaw\":")
				.Append(Json.N(num4))
				.Append(",\"pitch\":")
				.Append(Json.N(num5))
				.Append(",\"vx\":")
				.Append(Json.N(val2.x))
				.Append(",\"vy\":")
				.Append(Json.N(val2.y))
				.Append(",\"vz\":")
				.Append(Json.N(val2.z))
				.Append(",\"grounded\":")
				.Append((Object.op_Implicit((Object)(object)val.characterMotor) && val.characterMotor.isGrounded) ? 1 : 0)
				.Append(",\"hp\":")
				.Append(Json.N(healthComponent.health))
				.Append(",\"max_hp\":")
				.Append(Json.N(healthComponent.fullHealth))
				.Append(",\"shield\":")
				.Append(Json.N(healthComponent.shield))
				.Append(",\"alive\":")
				.Append(flag ? 1 : 0)
				.Append(",\"level\":")
				.Append(Json.N(val.level))
				.Append(",\"gold\":")
				.Append(Json.N(Object.op_Implicit((Object)(object)val.master) ? val.master.money : 0u))
				.Append(",\"items\":")
				.Append(num6)
				.Append(",\"kills\":")
				.Append(kills)
				.Append(",\"deaths\":")
				.Append(deaths)
				.Append(",\"pickups\":")
				.Append(pickups)
				.Append(",\"damage_dealt\":")
				.Append(Json.N(dmgDealt))
				.Append(",\"damage_taken\":")
				.Append(Json.N(dmgTaken))
				.Append(",\"enemies_alive\":")
				.Append(num7)
				.Append(",\"nearest_enemy_dist\":")
				.Append(Json.N(num8))
				.Append(",\"stage_clear_count\":")
				.Append(Run.instance.stageClearCount)
				.Append(",\"difficulty\":")
				.Append((int)Run.instance.selectedDifficulty)
				.Append(",\"elapsed\":")
				.Append(Json.N(Time.time - epochStart))
				.Append(",\"time_scale\":")
				.Append(Json.N(Time.timeScale));
			stringBuilder2.Append("\"scene\":").Append(Json.Q(s)).Append(",\"survivor\":")
				.Append(Json.Q(((Object)val).name.Replace("(Clone)", "")))
				.Append(",\"aim\":{\"x\":")
				.Append(Json.N(num))
				.Append(",\"y\":")
				.Append(Json.N(num2))
				.Append(",\"z\":")
				.Append(Json.N(num3))
				.Append(",\"yaw\":")
				.Append(Json.N(num4))
				.Append(",\"pitch\":")
				.Append(Json.N(num5))
				.Append('}')
				.Append(",\"enemies\":[");
			for (int i = 0; i < list.Count && i < 12; i++)
			{
				if (i > 0)
				{
					stringBuilder2.Append(',');
				}
				stringBuilder2.Append(list[i].Value);
			}
			stringBuilder2.Append(']');
		}
		else
		{
			stringBuilder.Append("\"x\":0,\"y\":0,\"z\":0,\"yaw\":0,\"pitch\":0,\"vx\":0,\"vy\":0,\"vz\":0,\"grounded\":0,\"hp\":0,\"max_hp\":1,\"shield\":0,\"alive\":0,\"level\":1,\"gold\":0,\"items\":0,\"kills\":" + kills + ",\"deaths\":" + deaths + ",\"pickups\":" + pickups + ",\"damage_dealt\":" + Json.N(dmgDealt) + ",\"damage_taken\":" + Json.N(dmgTaken) + ",\"enemies_alive\":0,\"nearest_enemy_dist\":999,\"stage_clear_count\":0,\"difficulty\":0,\"elapsed\":" + Json.N(Time.time - epochStart) + ",\"time_scale\":" + Json.N(Time.timeScale));
			stringBuilder2.Append("\"scene\":" + Json.Q(s) + ",\"enemies\":[]");
		}
		stringBuilder.Append('}');
		stringBuilder2.Append('}');
		lock (L)
		{
			stateJson = stringBuilder.ToString();
			privJson = stringBuilder2.ToString();
			tick++;
		}
	}

	private void StartListener()
	{
		int result = 7777;
		string environmentVariable = Environment.GetEnvironmentVariable("VIDYAGYM_BRIDGE_PORT");
		if (!string.IsNullOrEmpty(environmentVariable))
		{
			int.TryParse(environmentVariable, out result);
		}
		string[] commandLineArgs = Environment.GetCommandLineArgs();
		for (int i = 0; i < commandLineArgs.Length - 1; i++)
		{
			if (commandLineArgs[i] == "--vidyagym-port")
			{
				int.TryParse(commandLineArgs[i + 1], out result);
			}
		}
		TcpListener tl = new TcpListener(IPAddress.Loopback, result);
		tl.Start();
		lock (L)
		{
			listening = true;
		}
		Thread thread = new Thread((ThreadStart)delegate
		{
			Serve(tl);
		});
		thread.IsBackground = true;
		thread.Name = "vidya-bridge";
		thread.Start();
		((BaseUnityPlugin)this).Logger.LogInfo((object)("VidyaBridge listening on 127.0.0.1:" + result));
	}

	private void Serve(TcpListener tl)
	{
		while (true)
		{
			try
			{
				using TcpClient tcpClient = tl.AcceptTcpClient();
				tcpClient.NoDelay = true;
				NetworkStream stream = tcpClient.GetStream();
				StreamReader streamReader = new StreamReader(stream, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
				StreamWriter streamWriter = new StreamWriter(stream, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false))
				{
					AutoFlush = true,
					NewLine = "\n"
				};
				string line;
				while ((line = streamReader.ReadLine()) != null)
				{
					string value;
					try
					{
						value = Dispatch(line);
					}
					catch (Exception ex)
					{
						((BaseUnityPlugin)this).Logger.LogWarning((object)("protocol error: " + ex.Message));
						value = "{\"error\":" + Json.Q(ex.Message) + "}";
					}
					streamWriter.WriteLine(value);
				}
			}
			catch (Exception ex2)
			{
				((BaseUnityPlugin)this).Logger.LogWarning((object)("serve: " + ex2.Message));
				Thread.Sleep(100);
			}
		}
	}

	private string Dispatch(string line)
	{
		Dictionary<string, object> dictionary = Json.Obj(Json.Parse(line));
		string text = Json.Text(dictionary, "cmd", "");
		switch (text)
		{
		case "hello":
			return "{\"protocol\":3,\"game\":\"ror2\",\"game_version\":\"" + Application.version + "\",\"bridge_version\":\"0.1.0\",\"capabilities\":{\"reset\":\"in_place\",\"events_lossless\":true,\"deterministic\":false,\"ready\":false,\"frame_times\":true,\"timescale\":true}}";
		case "reset":
		{
			Dictionary<string, object> dictionary2 = (dictionary.ContainsKey("options") ? Json.Obj(dictionary["options"]) : null);
			ResetJob resetJob = new ResetJob
			{
				opts = (dictionary2 ?? new Dictionary<string, object>()),
				seed = (long)Json.Num(dictionary, "seed", 0.0)
			};
			lock (jobLock)
			{
				job = resetJob;
			}
			if (!resetJob.done.Wait(TimeSpan.FromSeconds(110.0)))
			{
				return "{\"error\":\"reset timed out\"}";
			}
			if (resetJob.error != null)
			{
				((BaseUnityPlugin)this).Logger.LogWarning((object)("reset failed: " + resetJob.error));
				return "{\"error\":" + Json.Q(resetJob.error) + "}";
			}
			return resetJob.reply;
		}
		case "act":
		{
			long num = (long)Json.Num(dictionary, "seq", 0.0);
			lock (L)
			{
				pendingSeq = num;
			}
			return "{\"seq\":" + num + "}";
		}
		case "observe":
			return Observe();
		case "close":
			return "{}";
		default:
			throw new Exception("unknown cmd: " + text);
		}
	}

	private string Observe()
	{
		Stopwatch stopwatch = Stopwatch.StartNew();
		while (stopwatch.ElapsedMilliseconds < 400)
		{
			lock (L)
			{
				if (appliedSeq >= pendingSeq)
				{
					break;
				}
			}
			Thread.Sleep(2);
		}
		lock (L)
		{
			float realtimeSinceStartup = Time.realtimeSinceStartup;
			StringBuilder stringBuilder = new StringBuilder();
			stringBuilder.Append("{\"epoch\":").Append(epoch).Append(",\"seq\":")
				.Append((appliedSeq < 0) ? "null" : appliedSeq.ToString())
				.Append(",\"tick\":")
				.Append(tick)
				.Append(",\"state\":")
				.Append(stateJson)
				.Append(",\"events\":[");
			for (int i = 0; i < events.Count; i++)
			{
				Ev ev = events[i];
				if (i > 0)
				{
					stringBuilder.Append(',');
				}
				stringBuilder.Append("{\"seq\":").Append(ev.seq).Append(",\"kind\":")
					.Append(Json.Q(ev.kind))
					.Append(",\"age_ms\":")
					.Append(Json.N((double)(realtimeSinceStartup - ev.at) * 1000.0))
					.Append(",\"tick\":")
					.Append(ev.tick)
					.Append(",\"payload\":")
					.Append(ev.payload)
					.Append('}');
			}
			events.Clear();
			stringBuilder.Append("],\"frame_interval_ms\":").Append(Json.N((double)frameDt * 1000.0)).Append(",\"frames\":")
				.Append(frames)
				.Append(",\"info\":{\"privileged\":")
				.Append(privJson)
				.Append("}}");
			return stringBuilder.ToString();
		}
	}
}
