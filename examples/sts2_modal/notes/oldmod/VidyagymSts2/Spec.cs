using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Settings;

namespace VidyagymSts2;

public sealed class Spec
{
	private static readonly HashSet<string> Keys = new HashSet<string>
	{
		"character", "encounter", "act", "deck", "relics", "potions", "potion_slots", "max_hp", "hp", "ascension",
		"seed", "fast_mode"
	};

	public CharacterModel Character;

	public EncounterModel Encounter;

	public ActModel Act;

	public List<(CardModel card, int upgrades)> Deck = new List<(CardModel, int)>();

	public List<RelicModel> Relics = new List<RelicModel>();

	public List<PotionModel> Potions = new List<PotionModel>();

	public int PotionSlots;

	public int MaxHp;

	public int Hp;

	public int Ascension;

	public long Seed;

	public FastModeType FastMode;

	private JsonObject _options = new JsonObject();

	public string RunSeed => Base36((ulong)Seed);

	public ulong EncounterSeed => (ulong)Seed;

	private static string Str(JsonObject o, string key)
	{
		return o[key]?.GetValue<string>() ?? throw new Exception("reset option '" + key + "' is required");
	}

	private static int IntOf(JsonNode? n, string key)
	{
		if (n == null)
		{
			throw new Exception("reset option '" + key + "' is required");
		}
		try
		{
			return n.GetValue<int>();
		}
		catch
		{
			double value = n.GetValue<double>();
			if (Math.Abs(value - Math.Round(value)) > 1E-09)
			{
				throw new Exception("reset option '" + key + "' must be an integer");
			}
			return (int)Math.Round(value);
		}
	}

	public static Spec Parse(JsonObject o)
	{
		//IL_06b8: Unknown result type (might be due to invalid IL or missing references)
		//IL_06d3: Unknown result type (might be due to invalid IL or missing references)
		//IL_06d5: Unknown result type (might be due to invalid IL or missing references)
		//IL_06bd: Unknown result type (might be due to invalid IL or missing references)
		//IL_06c2: Unknown result type (might be due to invalid IL or missing references)
		foreach (KeyValuePair<string, JsonNode> item in o)
		{
			if (!Keys.Contains(item.Key))
			{
				throw new Exception("unknown reset option '" + item.Key + "'");
			}
		}
		Spec spec = new Spec
		{
			_options = (JsonObject)o.DeepClone()
		};
		string ch = Str(o, "character");
		spec.Character = ModelDb.AllCharacters.FirstOrDefault((Func<CharacterModel, bool>)((CharacterModel c) => ((AbstractModel)c).Id.Entry == ch)) ?? throw new Exception("unknown character '" + ch + "'");
		string enc = Str(o, "encounter");
		spec.Encounter = ModelDb.AllEncounters.FirstOrDefault((Func<EncounterModel, bool>)((EncounterModel e) => ((AbstractModel)e).Id.Entry == enc)) ?? throw new Exception("unknown encounter '" + enc + "'");
		string act = Str(o, "act");
		spec.Act = ModelDb.Acts.FirstOrDefault((Func<ActModel, bool>)((ActModel a) => ((AbstractModel)a).Id.Entry == act)) ?? throw new Exception("unknown act '" + act + "'");
		if (spec.Act.Index < 0)
		{
			throw new Exception("act '" + act + "' has no index");
		}
		Dictionary<string, CardModel> dictionary = ModelDb.AllCards.ToDictionary((CardModel c) => ((AbstractModel)c).Id.Entry, (CardModel c) => c);
		foreach (JsonNode item2 in (o["deck"] as JsonArray) ?? throw new Exception("reset option 'deck' must be a list"))
		{
			JsonObject jsonObject = (item2 as JsonObject) ?? throw new Exception("deck entries are {id, upgrades}");
			foreach (KeyValuePair<string, JsonNode> item3 in jsonObject)
			{
				string key = item3.Key;
				if ((!(key == "id") && !(key == "upgrades")) || 1 == 0)
				{
					throw new Exception("unknown deck entry key '" + item3.Key + "'");
				}
			}
			string text = Str(jsonObject, "id");
			if (!dictionary.TryGetValue(text, out var value))
			{
				throw new Exception("unknown card '" + text + "'");
			}
			int num = ((jsonObject["upgrades"] != null) ? IntOf(jsonObject["upgrades"], "upgrades") : 0);
			if (num < 0 || num > value.MaxUpgradeLevel)
			{
				throw new Exception($"card '{text}' takes 0..{value.MaxUpgradeLevel} upgrades, not {num}");
			}
			spec.Deck.Add((value, num));
		}
		if (spec.Deck.Count == 0)
		{
			throw new Exception("the deck is empty");
		}
		Dictionary<string, RelicModel> dictionary2 = ModelDb.AllRelics.ToDictionary((RelicModel r) => ((AbstractModel)r).Id.Entry, (RelicModel r) => r);
		foreach (JsonNode item4 in (o["relics"] as JsonArray) ?? new JsonArray())
		{
			string value2 = item4.GetValue<string>();
			List<RelicModel> relics = spec.Relics;
			if (!dictionary2.TryGetValue(value2, out var value3))
			{
				throw new Exception("unknown relic '" + value2 + "'");
			}
			relics.Add(value3);
		}
		Dictionary<string, PotionModel> dictionary3 = ModelDb.AllPotions.ToDictionary((PotionModel p) => ((AbstractModel)p).Id.Entry, (PotionModel p) => p);
		foreach (JsonNode item5 in (o["potions"] as JsonArray) ?? new JsonArray())
		{
			string value4 = item5.GetValue<string>();
			List<PotionModel> potions = spec.Potions;
			if (!dictionary3.TryGetValue(value4, out var value5))
			{
				throw new Exception("unknown potion '" + value4 + "'");
			}
			potions.Add(value5);
		}
		spec.PotionSlots = IntOf(o["potion_slots"], "potion_slots");
		if (spec.PotionSlots < 0 || spec.PotionSlots > 5)
		{
			throw new Exception($"potion_slots must be 0..{5}");
		}
		if (spec.Potions.Count > spec.PotionSlots)
		{
			throw new Exception("more potions than potion slots");
		}
		spec.MaxHp = IntOf(o["max_hp"], "max_hp");
		spec.Hp = IntOf(o["hp"], "hp");
		if (spec.MaxHp < 1 || spec.Hp < 1 || spec.Hp > spec.MaxHp)
		{
			throw new Exception("need 1 <= hp <= max_hp");
		}
		spec.Ascension = IntOf(o["ascension"], "ascension");
		if (spec.Ascension < 0 || spec.Ascension > 10)
		{
			throw new Exception("ascension must be 0..10");
		}
		JsonNode jsonNode = o["seed"] ?? throw new Exception("reset option 'seed' is required");
		spec.Seed = jsonNode.GetValue<long>();
		if (spec.Seed < 0)
		{
			throw new Exception("seed must be >= 0");
		}
		string text2 = Str(o, "fast_mode");
		Spec spec2 = spec;
		spec2.FastMode = (FastModeType)(text2 switch
		{
			"normal" => 1, 
			"fast" => 2, 
			"instant" => 3, 
			_ => throw new Exception("fast_mode must be normal, fast or instant"), 
		});
		return spec;
	}

	public JsonObject Echo()
	{
		return (JsonObject)_options.DeepClone();
	}

	public string Canonical()
	{
		return _options.ToJsonString();
	}

	private static string Base36(ulong v)
	{
		if (v == 0L)
		{
			return "0";
		}
		List<char> list = new List<char>();
		while (v != 0)
		{
			list.Add("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"[(int)(v % 36)]);
			v /= 36;
		}
		list.Reverse();
		return new string(list.ToArray());
	}
}
