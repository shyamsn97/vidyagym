using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.TestSupport;

namespace VidyagymSts2;

public sealed class AgentSelector : ICardSelector
{
	private TaskCompletionSource<IEnumerable<CardModel>>? _tcs;

	private List<CardModel> _options = new List<CardModel>();

	private readonly SortedSet<int> _selected = new SortedSet<int>();

	public bool Pending => _tcs != null;

	public int Token { get; private set; }

	public int Min { get; private set; }

	public int Max { get; private set; }

	public IReadOnlyList<CardModel> Options => _options;

	public int SelectedCount => _selected.Count;

	public bool IsSelected(int i)
	{
		return _selected.Contains(i);
	}

	public Task<IEnumerable<CardModel>> GetSelectedCards(IEnumerable<CardModel> options, int minSelect, int maxSelect)
	{
		List<CardModel> list = options.ToList();
		if (list.Count == 0)
		{
			return Task.FromResult((IEnumerable<CardModel>)Array.Empty<CardModel>());
		}
		Abandon();
		_options = list.Take(40).ToList();
		Max = Math.Max(1, Math.Min(maxSelect, _options.Count));
		Min = Math.Max(0, Math.Min(minSelect, Max));
		_selected.Clear();
		Token++;
		_tcs = new TaskCompletionSource<IEnumerable<CardModel>>();
		Game.Event("choice_opened", new JsonObject
		{
			["options"] = _options.Count,
			["min"] = Min,
			["max"] = Max
		});
		return _tcs.Task;
	}

	public CardRewardSelection GetSelectedCardReward(IReadOnlyList<CardCreationResult> options, IReadOnlyList<CardRewardAlternative> alternatives)
	{
		//IL_0002: Unknown result type (might be due to invalid IL or missing references)
		//IL_0008: Unknown result type (might be due to invalid IL or missing references)
		return default(CardRewardSelection);
	}

	public void Choose(int i)
	{
		if (i < 0 || i >= _options.Count)
		{
			throw new Exception($"no choice option {i}");
		}
		if (Max == 1)
		{
			_selected.Clear();
			_selected.Add(i);
			Finish();
		}
		else if (!_selected.Remove(i))
		{
			if (_selected.Count >= Max)
			{
				throw new Exception($"already {Max} selected");
			}
			_selected.Add(i);
		}
	}

	public void Confirm()
	{
		if (_selected.Count < Min || _selected.Count > Max)
		{
			throw new Exception($"select {Min}..{Max} options first");
		}
		Finish();
	}

	public void Skip()
	{
		if (Min > 0)
		{
			throw new Exception("this choice cannot be skipped");
		}
		_selected.Clear();
		Finish();
	}

	private void Finish()
	{
		TaskCompletionSource<IEnumerable<CardModel>>? tcs = _tcs;
		List<CardModel> list = _selected.Select((int i) => _options[i]).ToList();
		_tcs = null;
		_options = new List<CardModel>();
		_selected.Clear();
		int min = (Max = 0);
		Min = min;
		Game.Event("choice_closed", new JsonObject { ["chosen"] = list.Count });
		tcs?.TrySetResult(list);
	}

	public void Abandon()
	{
		_tcs = null;
		_options = new List<CardModel>();
		_selected.Clear();
		int min = (Max = 0);
		Min = min;
	}
}
