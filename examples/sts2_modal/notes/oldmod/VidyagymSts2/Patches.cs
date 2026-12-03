using System;
using System.Reflection;
using System.Threading.Tasks;
using HarmonyLib;
using MegaCrit.Sts2.Core.Platform;
using MegaCrit.Sts2.Core.Platform.Steam;

namespace VidyagymSts2;

public static class Patches
{
	public static void Apply()
	{
		//IL_0005: Unknown result type (might be due to invalid IL or missing references)
		//IL_000b: Expected O, but got Unknown
		//IL_0021: Unknown result type (might be due to invalid IL or missing references)
		//IL_0027: Expected O, but got Unknown
		//IL_003d: Unknown result type (might be due to invalid IL or missing references)
		//IL_0043: Expected O, but got Unknown
		Harmony harmony = new Harmony("vidyagym.sts2");
		HarmonyMethod prefix = new HarmonyMethod(typeof(Patches).GetMethod("Skip", BindingFlags.Static | BindingFlags.NonPublic));
		HarmonyMethod prefix2 = new HarmonyMethod(typeof(Patches).GetMethod("SkipTask", BindingFlags.Static | BindingFlags.NonPublic));
		Type typeFromHandle = typeof(SteamRemoteSaveStore);
		Patch(harmony, AccessTools.Method(typeFromHandle, "WriteFile", new Type[2]
		{
			typeof(string),
			typeof(string)
		}, (Type[])null), prefix);
		Patch(harmony, AccessTools.Method(typeFromHandle, "WriteFile", new Type[2]
		{
			typeof(string),
			typeof(byte[])
		}, (Type[])null), prefix);
		Patch(harmony, AccessTools.Method(typeFromHandle, "WriteFileAsync", new Type[2]
		{
			typeof(string),
			typeof(string)
		}, (Type[])null), prefix2);
		Patch(harmony, AccessTools.Method(typeFromHandle, "WriteFileAsync", new Type[2]
		{
			typeof(string),
			typeof(byte[])
		}, (Type[])null), prefix2);
		Patch(harmony, AccessTools.Method(typeFromHandle, "DeleteFile", (Type[])null, (Type[])null), prefix);
		Patch(harmony, AccessTools.Method(typeFromHandle, "RenameFile", (Type[])null, (Type[])null), prefix);
		Patch(harmony, AccessTools.Method(typeFromHandle, "ForgetFile", (Type[])null, (Type[])null), prefix);
		Patch(harmony, AccessTools.Method(typeof(AchievementsUtil), "Unlock", (Type[])null, (Type[])null), prefix);
		Patch(harmony, AccessTools.Method(typeof(SteamStatsManager), "IncrementArchitectDamage", (Type[])null, (Type[])null), prefix);
	}

	private static void Patch(Harmony harmony, MethodBase? method, HarmonyMethod prefix)
	{
		if (method == null)
		{
			Bridge.Log("guard patch target not found; skipping one guard");
			return;
		}
		try
		{
			harmony.Patch(method, prefix, (HarmonyMethod)null, (HarmonyMethod)null, (HarmonyMethod)null);
		}
		catch (Exception ex)
		{
			Bridge.Log("guard patch " + method.Name + " failed: " + ex.Message);
		}
	}

	private static bool Skip()
	{
		return false;
	}

	private static bool SkipTask(ref Task __result)
	{
		__result = Task.CompletedTask;
		return false;
	}
}
