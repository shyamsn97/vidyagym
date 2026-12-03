using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Models;

namespace VidyagymSts2;

public static class Catalog
{
	private static Dictionary<string, int>? _cards;

	private static Dictionary<string, int>? _monsters;

	private static Dictionary<string, int>? _powers;

	private static Dictionary<string, int>? _potions;

	private static Dictionary<string, int>? _orbs;

	private static Dictionary<string, int> Index(IEnumerable<string> ids)
	{
		return ids.Distinct().OrderBy<string, string>((string s) => s, StringComparer.Ordinal).Select((string id, int i) => (id: id, i: i))
			.ToDictionary(((string id, int i) t) => t.id, ((string id, int i) t) => t.i + 1);
	}

	private static int Lookup(ref Dictionary<string, int>? map, Func<IEnumerable<string>> ids, string? id)
	{
		if (map == null)
		{
			map = Index(ids());
		}
		if (id == null || !map.TryGetValue(id, out var value))
		{
			return 0;
		}
		return value;
	}

	public static int CardIndex(string? id)
	{
		return Lookup(ref _cards, () => ModelDb.AllCards.Select((CardModel c) => ((AbstractModel)c).Id.Entry), id);
	}

	public static int MonsterIndex(string? id)
	{
		return Lookup(ref _monsters, () => ModelDb.Monsters.Select((MonsterModel m) => ((AbstractModel)m).Id.Entry), id);
	}

	public static int PowerIndex(string? id)
	{
		return Lookup(ref _powers, () => ModelDb.AllPowers.Select((PowerModel p) => ((AbstractModel)p).Id.Entry), id);
	}

	public static int PotionIndex(string? id)
	{
		return Lookup(ref _potions, () => ModelDb.AllPotions.Select((PotionModel p) => ((AbstractModel)p).Id.Entry), id);
	}

	public static int OrbIndex(string? id)
	{
		return Lookup(ref _orbs, () => ModelDb.Orbs.Select((OrbModel o) => ((AbstractModel)o).Id.Entry), id);
	}

	private static T Safe<T>(Func<T> f, T fallback)
	{
		try
		{
			return f();
		}
		catch
		{
			return fallback;
		}
	}

	private static JsonArray Ids(IEnumerable<string> ids)
	{
		return new JsonArray(((IEnumerable<string>)ids.Distinct().OrderBy<string, string>((string s) => s, StringComparer.Ordinal)).Select((Func<string, JsonNode>)((string s) => s)).ToArray());
	}

	public static JsonObject Build()
	{
		//IL_03e7: Unknown result type (might be due to invalid IL or missing references)
		//IL_03ec: Unknown result type (might be due to invalid IL or missing references)
		//IL_0412: Unknown result type (might be due to invalid IL or missing references)
		//IL_0417: Unknown result type (might be due to invalid IL or missing references)
		//IL_043d: Unknown result type (might be due to invalid IL or missing references)
		//IL_0442: Unknown result type (might be due to invalid IL or missing references)
		//IL_054c: Unknown result type (might be due to invalid IL or missing references)
		//IL_0551: Unknown result type (might be due to invalid IL or missing references)
		//IL_0717: Unknown result type (might be due to invalid IL or missing references)
		//IL_071c: Unknown result type (might be due to invalid IL or missing references)
		//IL_0823: Unknown result type (might be due to invalid IL or missing references)
		//IL_0828: Unknown result type (might be due to invalid IL or missing references)
		//IL_0875: Unknown result type (might be due to invalid IL or missing references)
		//IL_087a: Unknown result type (might be due to invalid IL or missing references)
		//IL_08a0: Unknown result type (might be due to invalid IL or missing references)
		//IL_08a5: Unknown result type (might be due to invalid IL or missing references)
		JsonArray jsonArray = new JsonArray();
		foreach (ActModel a in ModelDb.Acts)
		{
			jsonArray.Add(new JsonObject
			{
				["id"] = ((AbstractModel)a).Id.Entry,
				["index"] = a.Index,
				["default"] = Safe(() => a.IsDefault, fallback: false)
			});
		}
		JsonArray jsonArray2 = new JsonArray();
		foreach (CharacterModel c in ModelDb.AllCharacters)
		{
			jsonArray2.Add(new JsonObject
			{
				["id"] = ((AbstractModel)c).Id.Entry,
				["starting_hp"] = c.StartingHp,
				["max_energy"] = c.MaxEnergy,
				["card_pool"] = ((AbstractModel)c.CardPool).Id.Entry,
				["relic_pool"] = Safe(() => ((AbstractModel)c.RelicPool).Id.Entry, ""),
				["potion_pool"] = Safe(() => ((AbstractModel)c.PotionPool).Id.Entry, ""),
				["starting_deck"] = new JsonArray(c.StartingDeck.Select((Func<CardModel, JsonNode>)((CardModel x) => ((AbstractModel)x).Id.Entry)).ToArray()),
				["starting_relics"] = new JsonArray(((IEnumerable<RelicModel>)c.StartingRelics).Select((Func<RelicModel, JsonNode>)((RelicModel x) => ((AbstractModel)x).Id.Entry)).ToArray())
			});
		}
		JsonArray jsonArray3 = new JsonArray();
		Dictionary<string, string> dictionary = new Dictionary<string, string>();
		foreach (CardPoolModel allCardPool in ModelDb.AllCardPools)
		{
			foreach (CardModel allCard in allCardPool.AllCards)
			{
				dictionary.TryAdd(((AbstractModel)allCard).Id.Entry, ((AbstractModel)allCardPool).Id.Entry);
			}
		}
		foreach (CardModel c2 in ModelDb.AllCards.OrderBy<CardModel, string>((CardModel val) => ((AbstractModel)val).Id.Entry, StringComparer.Ordinal))
		{
			jsonArray3.Add(new JsonObject
			{
				["id"] = ((AbstractModel)c2).Id.Entry,
				["pool"] = (dictionary.TryGetValue(((AbstractModel)c2).Id.Entry, out var value) ? value : Safe(() => ((AbstractModel)c2.Pool).Id.Entry, "")),
				["type"] = ((object)c2.Type/*cast due to .constrained prefix*/).ToString(),
				["rarity"] = ((object)c2.Rarity/*cast due to .constrained prefix*/).ToString(),
				["target"] = ((object)c2.TargetType/*cast due to .constrained prefix*/).ToString(),
				["max_upgrade"] = c2.MaxUpgradeLevel,
				["cost"] = Safe(() => (!c2.EnergyCost.CostsX) ? c2.EnergyCost.Canonical : (-1), -2)
			});
		}
		JsonArray jsonArray4 = new JsonArray();
		foreach (ActModel act in ModelDb.Acts)
		{
			foreach (EncounterModel e in act.AllEncounters)
			{
				jsonArray4.Add(new JsonObject
				{
					["id"] = ((AbstractModel)e).Id.Entry,
					["room"] = ((object)e.RoomType/*cast due to .constrained prefix*/).ToString(),
					["act"] = ((AbstractModel)act).Id.Entry,
					["weak"] = Safe(() => e.IsWeak, fallback: false),
					["monsters"] = new JsonArray(Safe(() => e.AllPossibleMonsters.Select((Func<MonsterModel, JsonNode>)((MonsterModel m) => ((AbstractModel)m).Id.Entry)).ToArray(), Array.Empty<JsonNode>()))
				});
			}
		}
		Dictionary<string, string> dictionary2 = new Dictionary<string, string>();
		foreach (RelicPoolModel allRelicPool in ModelDb.AllRelicPools)
		{
			foreach (RelicModel allRelic in allRelicPool.AllRelics)
			{
				dictionary2.TryAdd(((AbstractModel)allRelic).Id.Entry, ((AbstractModel)allRelicPool).Id.Entry);
			}
		}
		JsonArray jsonArray5 = new JsonArray();
		foreach (RelicModel item in ModelDb.AllRelics.OrderBy<RelicModel, string>((RelicModel r) => ((AbstractModel)r).Id.Entry, StringComparer.Ordinal))
		{
			jsonArray5.Add(new JsonObject
			{
				["id"] = ((AbstractModel)item).Id.Entry,
				["rarity"] = ((object)item.Rarity/*cast due to .constrained prefix*/).ToString(),
				["pool"] = (dictionary2.TryGetValue(((AbstractModel)item).Id.Entry, out var value2) ? value2 : "")
			});
		}
		JsonArray jsonArray6 = new JsonArray();
		foreach (PotionModel p in ModelDb.AllPotions.OrderBy<PotionModel, string>((PotionModel val) => ((AbstractModel)val).Id.Entry, StringComparer.Ordinal))
		{
			jsonArray6.Add(new JsonObject
			{
				["id"] = ((AbstractModel)p).Id.Entry,
				["rarity"] = ((object)p.Rarity/*cast due to .constrained prefix*/).ToString(),
				["pool"] = Safe(() => ((AbstractModel)p.Pool).Id.Entry, ""),
				["usage"] = ((object)p.Usage/*cast due to .constrained prefix*/).ToString(),
				["target"] = ((object)p.TargetType/*cast due to .constrained prefix*/).ToString()
			});
		}
		return new JsonObject
		{
			["game_version"] = Game.GameVersion,
			["acts"] = jsonArray,
			["characters"] = jsonArray2,
			["cards"] = jsonArray3,
			["encounters"] = jsonArray4,
			["relics"] = jsonArray5,
			["potions"] = jsonArray6,
			["monsters"] = Ids(ModelDb.Monsters.Select((MonsterModel m) => ((AbstractModel)m).Id.Entry)),
			["powers"] = Ids(ModelDb.AllPowers.Select((PowerModel val) => ((AbstractModel)val).Id.Entry)),
			["orbs"] = Ids(ModelDb.Orbs.Select((OrbModel o) => ((AbstractModel)o).Id.Entry))
		};
	}
}
