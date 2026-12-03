using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Orbs;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.MonsterMoves.MonsterMoveStateMachine;

namespace VidyagymSts2;

public static class Summary
{
	public const int MaxLength = 4000;

	private static readonly Regex Tags = new Regex("\\[/?[a-zA-Z_]+[^\\]]*\\]", RegexOptions.Compiled);

	private static readonly string[] Phases = new string[6] { "loading", "your turn", "resolving", "card choice", "won", "lost" };

	private static readonly Regex Images = new Regex("\\[img[^\\]]*\\](.*?)\\[/img\\]", RegexOptions.Compiled);

	private static string Text(Func<object?> f)
	{
		try
		{
			object obj = f();
			LocString val = (LocString)((obj is LocString) ? obj : null);
			return Clean((val != null) ? val.GetFormattedText() : (obj?.ToString() ?? ""));
		}
		catch
		{
			return "";
		}
	}

	private static string IconWord(Match m)
	{
		string text = Path.GetFileNameWithoutExtension(m.Groups[1].Value).ToLowerInvariant();
		if (text.Contains("energy"))
		{
			return "energy";
		}
		if (text.Contains("star"))
		{
			return "star";
		}
		return text.Replace("_icon", "").Replace('_', ' ');
	}

	public static string Clean(string s)
	{
		s = Images.Replace(s, IconWord);
		s = Tags.Replace(s, "").Replace('\n', ' ').Replace('\t', ' ');
		StringBuilder stringBuilder = new StringBuilder(s.Length);
		string text = s;
		foreach (char c in text)
		{
			StringBuilder stringBuilder2 = stringBuilder;
			char value = ((c < ' ' || c >= '\u007f') ? (c switch
			{
				'’' => '\'', 
				'—' => '-', 
				'–' => '-', 
				_ => ' ', 
			}) : c);
			stringBuilder2.Append(value);
		}
		return Regex.Replace(stringBuilder.ToString(), " +", " ").Trim();
	}

	private static string PowerList(Creature c)
	{
		List<string> list = (from p in c.Powers
			where p.IsVisible
			select $"{Text(() => p.Title)} {p.DisplayAmount}").ToList();
		if (list.Count != 0)
		{
			return string.Join(", ", list);
		}
		return "none";
	}

	private static string Card(CardModel c, PileType pile)
	{
		//IL_011a: Unknown result type (might be due to invalid IL or missing references)
		//IL_00b7: Unknown result type (might be due to invalid IL or missing references)
		string value = (c.EnergyCost.CostsX ? "X" : SafeInt(() => c.EnergyCost.GetAmountToSpend()).ToString());
		string value2 = (c.HasStarCostX ? " +X stars" : ((c.CurrentStarCost > 0) ? $" +{SafeInt(() => c.GetStarCostWithModifiers())} stars" : ""));
		string value3 = "";
		try
		{
			value3 = Clean(c.GetDescriptionForPile(pile, (Creature)null));
		}
		catch
		{
		}
		return $"{Text(() => c.Title)} [{value}{value2}] {c.Type}: {value3}";
	}

	private static int SafeInt(Func<int> f)
	{
		try
		{
			return f();
		}
		catch
		{
			return 0;
		}
	}

	public static string Build(Player? me, ICombatState? cs, int phase, List<CardModel> hand, List<Creature> enemies, List<PotionModel?> potions, IReadOnlyList<CardModel> choices)
	{
		if (me == null || cs == null)
		{
			return "No fight in progress.";
		}
		StringBuilder stringBuilder = new StringBuilder();
		PlayerCombatState pcs = me.PlayerCombatState;
		StringBuilder stringBuilder2 = stringBuilder;
		StringBuilder stringBuilder3 = stringBuilder2;
		StringBuilder.AppendInterpolatedStringHandler handler = new StringBuilder.AppendInterpolatedStringHandler(10, 2, stringBuilder2);
		handler.AppendLiteral("Round ");
		handler.AppendFormatted(cs.RoundNumber);
		handler.AppendLiteral(", ");
		handler.AppendFormatted(Phases[Math.Clamp(phase, 0, Phases.Length - 1)]);
		handler.AppendLiteral(". ");
		stringBuilder3.Append(ref handler);
		stringBuilder2 = stringBuilder;
		StringBuilder stringBuilder4 = stringBuilder2;
		handler = new StringBuilder.AppendInterpolatedStringHandler(14, 4, stringBuilder2);
		handler.AppendFormatted(Text(() => me.Character.Title));
		handler.AppendLiteral(": HP ");
		handler.AppendFormatted(me.Creature.CurrentHp);
		handler.AppendLiteral("/");
		handler.AppendFormatted(me.Creature.MaxHp);
		handler.AppendLiteral(", block ");
		handler.AppendFormatted(me.Creature.Block);
		stringBuilder4.Append(ref handler);
		if (pcs != null)
		{
			stringBuilder2 = stringBuilder;
			StringBuilder stringBuilder5 = stringBuilder2;
			handler = new StringBuilder.AppendInterpolatedStringHandler(10, 2, stringBuilder2);
			handler.AppendLiteral(", energy ");
			handler.AppendFormatted(pcs.Energy);
			handler.AppendLiteral("/");
			handler.AppendFormatted(SafeInt(() => pcs.MaxEnergy));
			stringBuilder5.Append(ref handler);
			if (pcs.Stars > 0 || me.Character.ShouldAlwaysShowStarCounter)
			{
				stringBuilder2 = stringBuilder;
				StringBuilder stringBuilder6 = stringBuilder2;
				handler = new StringBuilder.AppendInterpolatedStringHandler(8, 1, stringBuilder2);
				handler.AppendLiteral(", stars ");
				handler.AppendFormatted(pcs.Stars);
				stringBuilder6.Append(ref handler);
			}
			stringBuilder2 = stringBuilder;
			StringBuilder stringBuilder7 = stringBuilder2;
			handler = new StringBuilder.AppendInterpolatedStringHandler(28, 3, stringBuilder2);
			handler.AppendLiteral(". Draw ");
			handler.AppendFormatted(pcs.DrawPile.Cards.Count);
			handler.AppendLiteral(", discard ");
			handler.AppendFormatted(pcs.DiscardPile.Cards.Count);
			handler.AppendLiteral(", exhaust ");
			handler.AppendFormatted(pcs.ExhaustPile.Cards.Count);
			handler.AppendLiteral(".");
			stringBuilder7.Append(ref handler);
		}
		stringBuilder2 = stringBuilder;
		StringBuilder stringBuilder8 = stringBuilder2;
		handler = new StringBuilder.AppendInterpolatedStringHandler(10, 1, stringBuilder2);
		handler.AppendLiteral(" Powers: ");
		handler.AppendFormatted(PowerList(me.Creature));
		handler.AppendLiteral(".");
		stringBuilder8.Append(ref handler);
		try
		{
			PlayerCombatState obj = pcs;
			OrbQueue val = ((obj != null) ? obj.OrbQueue : null);
			if (val != null && val.Capacity > 0)
			{
				IEnumerable<string> values = val.Orbs.Select((OrbModel o) => $"{Text(() => o.Title)} (passive {(int)o.PassiveVal}, evoke {(int)o.EvokeVal})");
				stringBuilder2 = stringBuilder;
				StringBuilder stringBuilder9 = stringBuilder2;
				handler = new StringBuilder.AppendInterpolatedStringHandler(24, 3, stringBuilder2);
				handler.AppendLiteral(" Orbs ");
				handler.AppendFormatted(val.Orbs.Count);
				handler.AppendLiteral("/");
				handler.AppendFormatted(val.Capacity);
				handler.AppendLiteral(", oldest first: ");
				handler.AppendFormatted((val.Orbs.Count == 0) ? "none" : string.Join(", ", values));
				handler.AppendLiteral(".");
				stringBuilder9.Append(ref handler);
			}
			Creature osty = me.Osty;
			if (osty != null)
			{
				stringBuilder.Append(osty.IsAlive ? $" Osty: HP {osty.CurrentHp}/{osty.MaxHp}, block {osty.Block}, powers: {PowerList(osty)}." : " Osty is dead.");
			}
		}
		catch
		{
		}
		stringBuilder.Append('\n');
		for (int num = 0; num < enemies.Count && num < 6; num++)
		{
			Creature e = enemies[num];
			string text = "";
			try
			{
				IReadOnlyList<Creature> targets = cs.PlayerCreatures;
				MonsterModel monster = e.Monster;
				object obj3;
				if (monster == null)
				{
					obj3 = null;
				}
				else
				{
					MoveState nextMove = monster.NextMove;
					obj3 = ((nextMove != null) ? nextMove.Intents.Select(delegate(AbstractIntent it)
					{
						//IL_005a: Unknown result type (might be due to invalid IL or missing references)
						//IL_0035: Unknown result type (might be due to invalid IL or missing references)
						//IL_003a: Unknown result type (might be due to invalid IL or missing references)
						string text3 = Text(() => it.GetIntentLabel((IEnumerable<Creature>)targets, e));
						return (text3.Length > 0) ? $"{it.IntentType} {text3}" : ((object)it.IntentType/*cast due to .constrained prefix*/).ToString();
					}) : null);
				}
				IEnumerable<string> enumerable = (IEnumerable<string>)obj3;
				if (enumerable != null)
				{
					text = string.Join(" + ", enumerable);
				}
			}
			catch
			{
			}
			stringBuilder2 = stringBuilder;
			StringBuilder stringBuilder10 = stringBuilder2;
			handler = new StringBuilder.AppendInterpolatedStringHandler(21, 5, stringBuilder2);
			handler.AppendLiteral("Enemy ");
			handler.AppendFormatted(num);
			handler.AppendLiteral(": ");
			handler.AppendFormatted(Text(delegate
			{
				MonsterModel monster2 = e.Monster;
				return (monster2 == null) ? null : monster2.Title;
			}));
			handler.AppendLiteral(" HP ");
			handler.AppendFormatted(e.CurrentHp);
			handler.AppendLiteral("/");
			handler.AppendFormatted(e.MaxHp);
			handler.AppendLiteral(", block ");
			handler.AppendFormatted(e.Block);
			stringBuilder10.Append(ref handler);
			stringBuilder.Append(e.IsHittable ? "" : " (not targetable)");
			stringBuilder2 = stringBuilder;
			StringBuilder stringBuilder11 = stringBuilder2;
			handler = new StringBuilder.AppendInterpolatedStringHandler(22, 2, stringBuilder2);
			handler.AppendLiteral("; intends ");
			handler.AppendFormatted((text.Length > 0) ? text : "nothing");
			handler.AppendLiteral("; powers: ");
			handler.AppendFormatted(PowerList(e));
			handler.AppendLiteral(".\n");
			stringBuilder11.Append(ref handler);
		}
		stringBuilder.Append("Hand:\n");
		for (int num2 = 0; num2 < hand.Count; num2++)
		{
			stringBuilder2 = stringBuilder;
			StringBuilder stringBuilder12 = stringBuilder2;
			handler = new StringBuilder.AppendInterpolatedStringHandler(5, 2, stringBuilder2);
			handler.AppendLiteral("  ");
			handler.AppendFormatted(num2);
			handler.AppendLiteral(": ");
			handler.AppendFormatted(Card(hand[num2], (PileType)2));
			handler.AppendLiteral("\n");
			stringBuilder12.Append(ref handler);
		}
		List<(PotionModel, int)> list = (from t in potions.Select((PotionModel p, int i) => (p: p, i: i))
			where t.p != null
			select t).ToList();
		if (list.Count > 0)
		{
			stringBuilder.Append("Potions: ");
			stringBuilder.Append(string.Join("; ", list.Select<(PotionModel, int), string>(((PotionModel p, int i) t) => $"{t.i}: {Text(() => t.p.Title)} ({Text(() => t.p.DynamicDescription)})")));
			stringBuilder.Append('\n');
		}
		if (choices.Count > 0)
		{
			stringBuilder2 = stringBuilder;
			StringBuilder stringBuilder13 = stringBuilder2;
			handler = new StringBuilder.AppendInterpolatedStringHandler(18, 2, stringBuilder2);
			handler.AppendLiteral("Choose ");
			handler.AppendFormatted(Game.Selector.Min);
			handler.AppendLiteral("-");
			handler.AppendFormatted(Game.Selector.Max);
			handler.AppendLiteral(" card(s):\n");
			stringBuilder13.Append(ref handler);
			for (int num3 = 0; num3 < choices.Count; num3++)
			{
				stringBuilder2 = stringBuilder;
				StringBuilder stringBuilder14 = stringBuilder2;
				handler = new StringBuilder.AppendInterpolatedStringHandler(5, 3, stringBuilder2);
				handler.AppendLiteral("  ");
				handler.AppendFormatted(num3);
				handler.AppendFormatted(Game.Selector.IsSelected(num3) ? "*" : "");
				handler.AppendLiteral(": ");
				handler.AppendFormatted(Card(choices[num3], (PileType)0));
				handler.AppendLiteral("\n");
				stringBuilder14.Append(ref handler);
			}
		}
		string text2 = stringBuilder.ToString();
		if (text2.Length <= 4000)
		{
			return text2;
		}
		return text2.Substring(0, 4000);
	}
}
