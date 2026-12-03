-- VidyaGym bridge for Balatro (protocol 3).
--
-- Appended to the game's main.lua by Lovely (see lovely.toml). It runs on the game's own thread:
-- love.update polls a non-blocking luasocket server once per frame, so replies never wait on
-- another thread and game state is only touched where the game itself touches it.
--
-- The bridge holds no task data. Every run parameter (deck, stake, seed, jokers, money, ...) is
-- sent by tasks.py in the reset options, and reset builds exactly that run.

VIDYAGYM = VIDYAGYM or {}
local VG = VIDYAGYM

local BRIDGE_VERSION = "0.2.0"
local PROTOCOL = 3

-- Action kinds, in the order of plugin.ACTION_KINDS (part of the protocol, not task data).
local KINDS = {
  "noop", "select_blind", "skip_blind", "reroll_boss", "play", "discard", "use",
  "sell_joker", "sell_consumable", "move_joker", "move_hand", "cash_out", "buy",
  "buy_and_use", "redeem", "open", "reroll", "end_shop", "pick", "skip_pack", "toggle",
}

-- Layout limits, mirrored by plugin.py.
local MAX_HAND, MAX_JOKERS, MAX_CONSUMABLES = 24, 16, 8
local MAX_SHOP, MAX_VOUCHERS, MAX_BOOSTERS, MAX_PACK, MAX_DECK, MAX_TAGS = 8, 4, 4, 8, 128, 16

-- The flat move table of plugin.MOVES: action {move = n} is entry n + 1, decoded to an action
-- kind, a slot `index` and a `target` (part of the protocol, not task data). Actions may also
-- be sent in the long form {kind, index, target, cards}.
local MOVES = {}
do
  local function add(kind, index, target) MOVES[#MOVES + 1] = { kind = kind, index = index or 0, target = target or 0 } end
  for _, k in ipairs({ 'noop', 'select_blind', 'skip_blind', 'reroll_boss', 'play', 'discard', 'cash_out',
                       'reroll', 'end_shop', 'skip_pack' }) do add(k) end
  for t = 0, MAX_HAND - 1 do add('toggle', 0, t) end
  for i = 0, MAX_CONSUMABLES - 1 do add('use', i) end
  for i = 0, MAX_JOKERS - 1 do add('sell_joker', i) end
  for i = 0, MAX_CONSUMABLES - 1 do add('sell_consumable', i) end
  for i = 0, MAX_JOKERS - 2 do add('move_joker', i, i + 1) end
  for i = 0, MAX_SHOP - 1 do add('buy', i) end
  for i = 0, MAX_SHOP - 1 do add('buy_and_use', i) end
  for i = 0, MAX_VOUCHERS - 1 do add('redeem', i) end
  for i = 0, MAX_BOOSTERS - 1 do add('open', i) end
  for i = 0, MAX_PACK - 1 do add('pick', i) end
end
local ROW = 16
local MAX_SUMMARY = 8000

-- Phases reported in state.phase.
local PHASE = { busy = 0, blind_select = 1, hand = 2, round_eval = 3, shop = 4, pack = 5, lost = 6, won = 7 }

local STABLE_FRAMES = 6  -- frames the game must look idle before `ready` is reported
local LIVE_FRAMES = 30   -- main-menu frames before the TCP port opens (the game loop is live)
local OBSERVE_WAIT_S = 5 -- how long observe waits for a pending act to be applied (frame hitch)

---------------------------------------------------------------------------------------------
-- JSON (small, strict enough for the protocol)
---------------------------------------------------------------------------------------------

local json = {}
do
  local escapes = { ['"'] = '\\"', ['\\'] = '\\\\', ['\b'] = '\\b', ['\f'] = '\\f',
                    ['\n'] = '\\n', ['\r'] = '\\r', ['\t'] = '\\t' }
  local function esc(s)
    return s:gsub('[%c"\\]', function(c) return escapes[c] or string.format('\\u%04x', c:byte()) end)
  end
  local function is_array(t)
    if t.__array then return true end
    local n = 0
    for k in pairs(t) do
      if type(k) ~= 'number' then return false end
      n = n + 1
    end
    return n > 0 and n == #t
  end
  local encode
  encode = function(v, out)
    local tv = type(v)
    if v == nil or v == json.null then out[#out + 1] = 'null'
    elseif tv == 'boolean' then out[#out + 1] = v and 'true' or 'false'
    elseif tv == 'number' then
      if v ~= v or v == math.huge or v == -math.huge then out[#out + 1] = '0'
      elseif v == math.floor(v) and math.abs(v) < 1e15 then out[#out + 1] = string.format('%d', v)
      else out[#out + 1] = string.format('%.6g', v) end
    elseif tv == 'string' then out[#out + 1] = '"' .. esc(v) .. '"'
    elseif tv == 'table' then
      if is_array(v) then
        out[#out + 1] = '['
        for i = 1, #v do
          if i > 1 then out[#out + 1] = ',' end
          encode(v[i], out)
        end
        out[#out + 1] = ']'
      else
        out[#out + 1] = '{'
        local first = true
        local keys = {}
        for k in pairs(v) do if k ~= '__array' then keys[#keys + 1] = tostring(k) end end
        table.sort(keys)
        for _, k in ipairs(keys) do
          if not first then out[#out + 1] = ',' end
          first = false
          out[#out + 1] = '"' .. esc(k) .. '":'
          local val = v[k]
          if val == nil then val = v[tonumber(k)] end
          encode(val, out)
        end
        out[#out + 1] = '}'
      end
    else out[#out + 1] = 'null' end
  end
  json.null = setmetatable({}, { __tostring = function() return 'null' end })
  function json.encode(v)
    local out = {}
    encode(v, out)
    return table.concat(out)
  end
  function json.array(t) t = t or {}; t.__array = true; return t end

  local function decode_error(s, i, msg) error(string.format('bad JSON at %d: %s', i, msg), 0) end
  local decode_value
  local function skip(s, i) return s:find('[^ \t\r\n]', i) or #s + 1 end
  local function decode_string(s, i)
    local out, j = {}, i + 1
    while true do
      local c = s:sub(j, j)
      if c == '' then decode_error(s, j, 'unterminated string') end
      if c == '"' then return table.concat(out), j + 1 end
      if c == '\\' then
        local n = s:sub(j + 1, j + 1)
        local map = { b = '\b', f = '\f', n = '\n', r = '\r', t = '\t', ['"'] = '"', ['\\'] = '\\', ['/'] = '/' }
        if map[n] then out[#out + 1] = map[n]; j = j + 2
        elseif n == 'u' then
          local code = tonumber(s:sub(j + 2, j + 5), 16) or 63
          if code < 128 then out[#out + 1] = string.char(code) else out[#out + 1] = '?' end
          j = j + 6
        else decode_error(s, j, 'bad escape') end
      else out[#out + 1] = c; j = j + 1 end
    end
  end
  decode_value = function(s, i)
    i = skip(s, i)
    local c = s:sub(i, i)
    if c == '{' then
      local obj = {}
      i = skip(s, i + 1)
      if s:sub(i, i) == '}' then return obj, i + 1 end
      while true do
        i = skip(s, i)
        if s:sub(i, i) ~= '"' then decode_error(s, i, 'expected key') end
        local k; k, i = decode_string(s, i)
        i = skip(s, i)
        if s:sub(i, i) ~= ':' then decode_error(s, i, 'expected :') end
        local v; v, i = decode_value(s, i + 1)
        obj[k] = v
        i = skip(s, i)
        local d = s:sub(i, i)
        if d == '}' then return obj, i + 1 end
        if d ~= ',' then decode_error(s, i, 'expected , or }') end
        i = i + 1
      end
    elseif c == '[' then
      local arr = json.array({})
      i = skip(s, i + 1)
      if s:sub(i, i) == ']' then return arr, i + 1 end
      while true do
        local v; v, i = decode_value(s, i)
        arr[#arr + 1] = v
        i = skip(s, i)
        local d = s:sub(i, i)
        if d == ']' then return arr, i + 1 end
        if d ~= ',' then decode_error(s, i, 'expected , or ]') end
        i = i + 1
      end
    elseif c == '"' then return decode_string(s, i)
    elseif s:sub(i, i + 3) == 'true' then return true, i + 4
    elseif s:sub(i, i + 4) == 'false' then return false, i + 5
    elseif s:sub(i, i + 3) == 'null' then return json.null, i + 4
    else
      local num = s:match('^-?%d+%.?%d*[eE]?[-+]?%d*', i)
      if not num or num == '' then decode_error(s, i, 'unexpected character') end
      return tonumber(num), i + #num
    end
  end
  function json.decode(s)
    local v, i = decode_value(s, 1)
    i = skip(s, i)
    if i <= #s then decode_error(s, i, 'trailing characters') end
    return v
  end
end
VG.json = json

local function is_null(v) return v == nil or v == json.null end
local function log(msg) print('[vidyagym] ' .. tostring(msg)) end

---------------------------------------------------------------------------------------------
-- Catalog ids: 1 + rank of the key in the sorted key list of each game table (0 = none).
---------------------------------------------------------------------------------------------

local IDS = nil
local function sorted_keys(t)
  local keys = {}
  for k in pairs(t) do keys[#keys + 1] = k end
  table.sort(keys)
  return keys
end
local function ids()
  if IDS then return IDS end
  IDS = { centers = {}, blinds = {}, tags = {}, hands = {} }
  for i, k in ipairs(sorted_keys(G.P_CENTERS)) do IDS.centers[k] = i end
  for i, k in ipairs(sorted_keys(G.P_BLINDS)) do IDS.blinds[k] = i end
  for i, k in ipairs(sorted_keys(G.P_TAGS)) do IDS.tags[k] = i end
  for i, k in ipairs(G.handlist) do IDS.hands[k] = i end
  return IDS
end

local SUITS = { Spades = 1, Hearts = 2, Clubs = 3, Diamonds = 4 }
local SUIT_LETTER = { S = 'Spades', H = 'Hearts', C = 'Clubs', D = 'Diamonds' }
local EDITIONS = { foil = 1, holo = 2, polychrome = 3, negative = 4 }
local SEALS = { Gold = 1, Red = 2, Blue = 3, Purple = 4 }
local KIND_OF_SET = { Default = 1, Enhanced = 1, Joker = 2, Tarot = 3, Planet = 4, Spectral = 5, Voucher = 6, Booster = 7 }
local RANK_NAMES = { [11] = 'Jack', [12] = 'Queen', [13] = 'King', [14] = 'Ace' }

local function catalog()
  local centers, blinds, tags, stakes = json.array(), json.array(), json.array(), json.array()
  for _, k in ipairs(sorted_keys(G.P_CENTERS)) do
    local v = G.P_CENTERS[k]
    centers[#centers + 1] = {
      key = k, set = v.set or '', name = v.name or k, rarity = v.rarity or 0, cost = v.cost or 0,
      order = v.order or 0, kind = v.kind or '', config = v.config or {},
      eternal_compat = v.eternal_compat and true or false,
      perishable_compat = v.perishable_compat and true or false,
      requires = v.requires or json.array(),
    }
  end
  for _, k in ipairs(sorted_keys(G.P_BLINDS)) do
    local v = G.P_BLINDS[k]
    blinds[#blinds + 1] = {
      key = k, name = v.name or k, dollars = v.dollars or 0, mult = v.mult or 0,
      boss = v.boss and { min = v.boss.min or 0, max = v.boss.max or 0, showdown = v.boss.showdown and true or false } or json.null,
    }
  end
  for _, k in ipairs(sorted_keys(G.P_TAGS)) do
    local v = G.P_TAGS[k]
    tags[#tags + 1] = { key = k, name = v.name or k, min_ante = v.min_ante or 0, requires = v.requires or json.null }
  end
  for i, v in ipairs(G.P_CENTER_POOLS.Stake or {}) do
    stakes[#stakes + 1] = { key = v.key, name = v.name, stake_level = v.stake_level or i }
  end
  local hands = json.array()
  for _, h in ipairs(G.handlist) do hands[#hands + 1] = h end
  return { game_version = G.VERSION, centers = centers, blinds = blinds, tags = tags, stakes = stakes, hands = hands }
end

---------------------------------------------------------------------------------------------
-- Session state
---------------------------------------------------------------------------------------------

VG.epoch = 0
VG.applied = nil       -- seq of the newest applied action (nil before the first)
VG.pending = nil       -- {seq, action} waiting for the next update
VG.events = {}
VG.event_seq = -1
VG.frames = 0
VG.frame_ms = 16.7
VG.stable = 0
VG.ready = false
VG.last_ok = 1
VG.last_reason = ''
VG.job = nil           -- coroutine of a deferred reply (reset)
VG.built = nil
VG.prev = nil

local function now() return love.timer.getTime() end

local function event(kind, payload)
  VG.event_seq = VG.event_seq + 1
  VG.events[#VG.events + 1] = { seq = VG.event_seq, kind = kind, tick = VG.frames, payload = payload or {}, at = now() }
end

---------------------------------------------------------------------------------------------
-- Reading the game
---------------------------------------------------------------------------------------------

local function num(v) v = tonumber(v); if not v or v ~= v then return 0 end; return v end
local function int(v) return math.floor(num(v) + 0.5) end

local function edition_of(card)
  if card.edition then
    for k, i in pairs(EDITIONS) do if card.edition[k] then return i end end
  end
  return 0
end

local function card_row(card, usable)
  local row = {}
  for i = 1, ROW do row[i] = 0 end
  if not card then return row end
  local center = card.config and card.config.center or {}
  local set = card.ability and card.ability.set or center.set
  row[1] = KIND_OF_SET[set] or 0
  row[2] = ids().centers[center.key] or 0
  if card.base and card.base.id and (set == 'Default' or set == 'Enhanced') then
    row[3] = card.base.id
    row[4] = SUITS[card.base.suit] or 0
  end
  row[5] = edition_of(card)
  row[6] = SEALS[card.seal] or 0
  row[7] = int(card.cost)
  row[8] = int(card.sell_cost)
  local ab = card.ability or {}
  row[9] = ab.eternal and 1 or 0
  row[10] = ab.perishable and 1 or 0
  row[11] = ab.perishable and int(ab.perish_tally) or 0
  row[12] = ab.rental and 1 or 0
  row[13] = card.debuff and 1 or 0
  row[14] = card.facing == 'back' and 1 or 0
  row[15] = card.highlighted and 1 or 0
  row[16] = usable and 1 or 0
  return row
end

local function rows(area, max, usable_fn)
  local out = json.array()
  local cards = area and area.cards or {}
  for i = 1, max do
    local card = cards[i]
    out[i] = json.array(card_row(card, card and usable_fn and usable_fn(card)))
  end
  return out, math.min(#cards, max)
end

local function ui_text(node, out)
  if type(node) ~= 'table' then return end
  local cfg = node.config
  if cfg then
    if cfg.text then out[#out + 1] = tostring(cfg.text) end
    local obj = cfg.object
    if obj and obj.strings then
      local s = obj.strings[1]
      if s and s.string then out[#out + 1] = tostring(s.string) end
    end
  end
  for _, child in ipairs(node.nodes or node) do
    if type(child) == 'table' and child ~= node then ui_text(child, out) end
  end
end

-- The card's effect text, as the game words it. The game builds it as UI nodes; DynaText objects
-- would register in the game's global instance lists and never be freed, so they are replaced by
-- plain tables while the text is built, and anything else created is removed again. Cached per
-- card and ability values, since VidyaGym polls observe while it waits for `ready`.
local TEXT_CACHE = setmetatable({}, { __mode = 'k' })
local function signature(card)
  local parts = { tostring(card.config.center.key), tostring(card.facing), tostring(card.debuff) }
  local function add(t, depth)
    if type(t) ~= 'table' or depth > 2 then return end
    local keys = {}
    for k in pairs(t) do keys[#keys + 1] = tostring(k) end
    table.sort(keys)
    for _, k in ipairs(keys) do
      local v = t[k]; if v == nil then v = t[tonumber(k)] end
      if type(v) == 'table' then add(v, depth + 1) else parts[#parts + 1] = k .. '=' .. tostring(v) end
    end
  end
  add(card.ability, 0)
  return table.concat(parts, ';')
end

local function fake_dynatext(config)
  local out = {}
  local strings = config and config.string
  if type(strings) ~= 'table' then strings = { strings } end
  for _, part in ipairs(strings) do
    if type(part) == 'table' then
      if part.string then out[#out + 1] = tostring(part.string)
      elseif part.ref_table then out[#out + 1] = tostring(part.ref_table[part.ref_value]) end
    elseif part ~= nil then out[#out + 1] = tostring(part) end
  end
  return { strings = { { string = table.concat(out, ' ') } }, remove = function() end }
end

local function effect_text(card)
  local sig = signature(card)
  local cached = TEXT_CACHE[card]
  if cached and cached.sig == sig then return cached.text end
  local lists = { G.I.MOVEABLE, G.I.NODE, G.I.SPRITE, G.I.UIBOX, G.I.POPUP, G.MOVEABLES }
  local sizes = {}
  for i, l in ipairs(lists) do sizes[i] = #l end
  local real = DynaText
  DynaText = fake_dynatext
  local ok, ui = pcall(function() return card:generate_UIBox_ability_table() end)
  DynaText = real
  for i, l in ipairs(lists) do
    for j = #l, sizes[i] + 1, -1 do
      local obj = l[j]
      if obj and obj.remove then pcall(obj.remove, obj) end
      if l[j] == obj then table.remove(l, j) end
    end
  end
  local text = ''
  if ok and ui and ui.main then
    local parts = {}
    for _, line in ipairs(ui.main) do ui_text(line, parts) end
    text = table.concat(parts, ' '):gsub('%s+', ' ')
  end
  TEXT_CACHE[card] = { sig = sig, text = text }
  return text
end

local function describe_card(card)
  local center = card.config and card.config.center or {}
  local set = card.ability and card.ability.set or center.set
  local name
  if set == 'Default' or set == 'Enhanced' then
    local r = card.base and card.base.id or 0
    name = (RANK_NAMES[r] or tostring(r)) .. ' of ' .. tostring(card.base and card.base.suit or '?')
    if set == 'Enhanced' then name = name .. ' [' .. tostring(center.name) .. ']' end
  else
    name = tostring(center.name or center.key)
  end
  local tags = {}
  local ed = card.edition and (card.edition.type or '') or ''
  if ed ~= '' then tags[#tags + 1] = ed end
  if card.seal then tags[#tags + 1] = card.seal .. ' seal' end
  local ab = card.ability or {}
  if ab.eternal then tags[#tags + 1] = 'eternal' end
  if ab.perishable then tags[#tags + 1] = 'perishable ' .. tostring(ab.perish_tally) end
  if ab.rental then tags[#tags + 1] = 'rental' end
  if card.debuff then tags[#tags + 1] = 'debuffed' end
  if card.facing == 'back' then tags[#tags + 1] = 'face down' end
  if #tags > 0 then name = name .. ' (' .. table.concat(tags, ', ') .. ')' end
  if set ~= 'Default' and card.facing ~= 'back' then
    local text = effect_text(card)
    if text ~= '' then name = name .. ': ' .. text end
  end
  return name
end

local function blind_effect(key)
  local ok, text = pcall(function()
    local loc = G.localization.descriptions.Blind[key]
    if not loc or not loc.text then return '' end
    local parts = {}
    for _, line in ipairs(loc.text) do parts[#parts + 1] = line end
    return table.concat(parts, ' '):gsub('{[^}]*}', '')
  end)
  return ok and text or ''
end

local function cash_out_button()
  if not G.round_eval then return nil end
  for _, box in ipairs(G.I.UIBOX or {}) do
    local b = box.get_UIE_by_ID and box:get_UIE_by_ID('cash_out_button')
    if b then return b end
  end
  return nil
end

local function current_phase()
  if not G.GAME or G.STAGE ~= G.STAGES.RUN then return PHASE.busy end
  if G.STATE == G.STATES.GAME_OVER then return PHASE.lost end
  if G.GAME.won and G.OVERLAY_MENU then return PHASE.won end
  if G.OVERLAY_MENU or G.screenwipe then return PHASE.busy end
  local s = G.STATE
  if s == G.STATES.BLIND_SELECT and G.blind_select and G.blind_select_opts then return PHASE.blind_select end
  if s == G.STATES.SELECTING_HAND and G.buttons and G.hand and #G.hand.cards > 0 then return PHASE.hand end
  if s == G.STATES.ROUND_EVAL and cash_out_button() then return PHASE.round_eval end
  if s == G.STATES.SHOP and G.shop and G.shop_jokers then return PHASE.shop end
  if (s == G.STATES.TAROT_PACK or s == G.STATES.PLANET_PACK or s == G.STATES.SPECTRAL_PACK or
      s == G.STATES.STANDARD_PACK or s == G.STATES.BUFFOON_PACK) and G.pack_cards and G.pack_cards.cards and #G.pack_cards.cards > 0 then
    return PHASE.pack
  end
  return PHASE.busy
end

local function game_idle()
  if G.CONTROLLER.locked then return false end
  for _, v in pairs(G.CONTROLLER.locks) do if v then return false end end
  for _, ev in ipairs(G.E_MANAGER.queues.base) do
    if ev.blocking and not ev.complete then return false end
  end
  return true
end

local function pack_kind()
  local s = G.STATE
  if s == G.STATES.TAROT_PACK then return 1 elseif s == G.STATES.PLANET_PACK then return 2
  elseif s == G.STATES.SPECTRAL_PACK then return 3 elseif s == G.STATES.STANDARD_PACK then return 4
  elseif s == G.STATES.BUFFOON_PACK then return 5 end
  return 0
end

local function can_afford(cost) return num(cost) <= num(G.GAME.dollars) - num(G.GAME.bankrupt_at) end

local function has_room(card)
  if not card.ability then return false end
  local neg = card.edition and card.edition.negative and 1 or 0
  if card.ability.set == 'Joker' then return #G.jokers.cards < G.jokers.config.card_limit + neg end
  if card.ability.consumeable then return #G.consumeables.cards < G.consumeables.config.card_limit + neg end
  return true
end

local function safe(fn, ...)
  local ok, v = pcall(fn, ...)
  return ok and v
end

local function snapshot_state()
  local g = G.GAME
  local phase = current_phase()
  local in_run = g and G.STAGE == G.STAGES.RUN and G.hand ~= nil
  local st = {
    phase = phase, ante = 0, round = 0, win_ante = 0, stake = 0, dollars = 0, hands_left = 0,
    discards_left = 0, hand_size = 0, joker_slots = 0, consumable_slots = 0, chips = 0,
    blind_chips = 0, blind_on_deck = 0, blind = 0, boss = 0, small_tag = 0, big_tag = 0,
    reroll_cost = 0, deck_count = 0, discard_count = 0, pack_kind = 0, pack_choices = 0,
    hands_played = 0, won = 0, lost = 0, last_action_ok = VG.last_ok, can_reroll_boss = 0,
  }
  local empty = function(n) local a = json.array(); for i = 1, n do local r = json.array(); for j = 1, ROW do r[j] = 0 end; a[i] = r end; return a end
  st.hand, st.jokers, st.consumables = empty(MAX_HAND), empty(MAX_JOKERS), empty(MAX_CONSUMABLES)
  st.shop, st.vouchers, st.boosters, st.pack, st.deck = empty(MAX_SHOP), empty(MAX_VOUCHERS), empty(MAX_BOOSTERS), empty(MAX_PACK), empty(MAX_DECK)
  st.hand_count, st.joker_count, st.consumable_count, st.shop_count, st.voucher_count, st.booster_count, st.pack_count = 0, 0, 0, 0, 0, 0, 0
  st.tags = json.array(); for i = 1, MAX_TAGS do st.tags[i] = 0 end
  st.tag_count = 0
  st.poker_hands = json.array()
  for i = 1, 12 do st.poker_hands[i] = json.array({ 0, 0, 0, 0 }) end
  local lines = {}
  if not in_run then
    st.summary = 'The run is loading.'
    return st
  end
  local I = ids()
  local rr = g.round_resets
  st.ante, st.round, st.win_ante, st.stake = int(rr.ante), int(g.round), int(g.win_ante), int(g.stake)
  st.dollars = int(g.dollars)
  st.hands_left, st.discards_left = int(g.current_round.hands_left), int(g.current_round.discards_left)
  st.hand_size = int(G.hand.config.card_limit)
  st.joker_slots, st.consumable_slots = int(G.jokers.config.card_limit), int(G.consumeables.config.card_limit)
  st.chips = int(g.chips)
  st.blind_chips = g.blind and int(g.blind.chips) or 0
  st.blind_on_deck = ({ Small = 1, Big = 2, Boss = 3 })[g.blind_on_deck or ''] or 0
  st.blind = g.blind and g.blind.config and g.blind.config.blind and I.blinds[g.blind.config.blind.key] or 0
  st.boss = I.blinds[rr.blind_choices and rr.blind_choices.Boss or ''] or 0
  st.small_tag = I.tags[rr.blind_tags and rr.blind_tags.Small or ''] or 0
  st.big_tag = I.tags[rr.blind_tags and rr.blind_tags.Big or ''] or 0
  st.reroll_cost = int(g.current_round.reroll_cost)
  st.deck_count, st.discard_count = #G.deck.cards, #G.discard.cards
  st.pack_kind = phase == PHASE.pack and pack_kind() or 0
  st.pack_choices = phase == PHASE.pack and int(g.pack_choices) or 0
  st.hands_played = int(g.hands_played)
  st.won = g.won and 1 or 0
  st.can_reroll_boss = (phase == PHASE.blind_select and can_afford(10) and (g.used_vouchers.v_retcon or
    (g.used_vouchers.v_directors_cut and not rr.boss_rerolled))) and 1 or 0
  st.lost = G.STATE == G.STATES.GAME_OVER and 1 or 0

  st.hand, st.hand_count = rows(G.hand, MAX_HAND)
  st.jokers, st.joker_count = rows(G.jokers, MAX_JOKERS, function(c) return safe(c.can_sell_card, c) end)
  st.consumables, st.consumable_count = rows(G.consumeables, MAX_CONSUMABLES, function(c) return safe(c.can_use_consumeable, c) end)
  st.deck = rows(G.deck, MAX_DECK)
  if phase == PHASE.shop then
    st.shop, st.shop_count = rows(G.shop_jokers, MAX_SHOP, function(c) return can_afford(c.cost) and has_room(c) end)
    st.vouchers, st.voucher_count = rows(G.shop_vouchers, MAX_VOUCHERS, function(c) return can_afford(c.cost) end)
    st.boosters, st.booster_count = rows(G.shop_booster, MAX_BOOSTERS, function(c) return c.cost <= 0 or can_afford(c.cost) end)
  end
  if phase == PHASE.pack then
    st.pack, st.pack_count = rows(G.pack_cards, MAX_PACK, function(c)
      if c.ability.set == 'Joker' then return has_room(c) end
      if c.ability.consumeable then return safe(c.can_use_consumeable, c) end
      return true
    end)
  end
  for i, tag in ipairs(g.tags or {}) do
    if i <= MAX_TAGS then st.tags[i] = I.tags[tag.key] or 0 end
  end
  st.tag_count = math.min(#(g.tags or {}), MAX_TAGS)
  for i, name in ipairs(G.handlist) do
    local h = g.hands[name]
    if h and i <= 12 then st.poker_hands[i] = json.array({ int(h.level), int(h.chips), int(h.mult), int(h.played) }) end
  end

  -- The same in words.
  local names = { [0] = 'busy', 'choose a blind', 'play a hand', 'round won (cash out)', 'shop', 'booster pack', 'run lost', 'run won' }
  lines[#lines + 1] = string.format('Phase: %s. Ante %d/%d, round %d, stake %d. $%d. Hands %d, discards %d, hand size %d.',
    names[phase] or '?', st.ante, st.win_ante, st.round, st.stake, st.dollars, st.hands_left, st.discards_left, st.hand_size)
  if g.blind and g.blind.name and g.blind.name ~= '' and phase ~= PHASE.blind_select then
    lines[#lines + 1] = string.format('Blind: %s, score %d of %d. %s', g.blind.name, st.chips, st.blind_chips,
      g.blind.config.blind.key and blind_effect(g.blind.config.blind.key) or '')
  end
  if phase == PHASE.blind_select then
    local boss_key = rr.blind_choices.Boss
    local boss = G.P_BLINDS[boss_key]
    lines[#lines + 1] = string.format('Next: %s blind. Boss this ante: %s (%s). Skip tags: small %s, big %s.',
      tostring(g.blind_on_deck), boss and boss.name or '?', blind_effect(boss_key),
      rr.blind_tags.Small and G.P_TAGS[rr.blind_tags.Small] and G.P_TAGS[rr.blind_tags.Small].name or '-',
      rr.blind_tags.Big and G.P_TAGS[rr.blind_tags.Big] and G.P_TAGS[rr.blind_tags.Big].name or '-')
  end
  local function list(title, area, max)
    if not area or #area.cards == 0 then return end
    lines[#lines + 1] = title .. ':'
    for i, c in ipairs(area.cards) do
      if i > max then break end
      local price = ''
      if title:find('Shop') or title:find('Voucher') or title:find('Booster') then price = ' $' .. int(c.cost) end
      lines[#lines + 1] = string.format('  %d. %s%s', i - 1, describe_card(c), price)
    end
  end
  list('Jokers (' .. #G.jokers.cards .. '/' .. st.joker_slots .. ')', G.jokers, MAX_JOKERS)
  list('Consumables (' .. #G.consumeables.cards .. '/' .. st.consumable_slots .. ')', G.consumeables, MAX_CONSUMABLES)
  if phase == PHASE.hand or phase == PHASE.pack then list('Hand', G.hand, MAX_HAND) end
  if phase == PHASE.shop then
    list('Shop', G.shop_jokers, MAX_SHOP)
    list('Vouchers', G.shop_vouchers, MAX_VOUCHERS)
    list('Boosters', G.shop_booster, MAX_BOOSTERS)
    lines[#lines + 1] = 'Reroll: $' .. st.reroll_cost
  end
  if phase == PHASE.pack then
    lines[#lines + 1] = 'Choices left: ' .. st.pack_choices
    list('Pack', G.pack_cards, MAX_PACK)
  end
  if st.tag_count > 0 then
    local t = {}
    for _, tag in ipairs(g.tags) do t[#t + 1] = tag.name or tag.key end
    lines[#lines + 1] = 'Tags: ' .. table.concat(t, ', ')
  end
  local hl = {}
  for _, name in ipairs(G.handlist) do
    local h = g.hands[name]
    if h and (h.visible or h.played > 0 or h.level > 1) then
      hl[#hl + 1] = string.format('%s L%d %dx%d', name, h.level, h.chips, h.mult)
    end
  end
  lines[#lines + 1] = 'Hand levels: ' .. table.concat(hl, '; ')
  if VG.last_ok == 0 and VG.last_reason ~= '' then lines[#lines + 1] = 'Last action rejected: ' .. VG.last_reason end
  local text = table.concat(lines, '\n'):gsub('[^\n\32-\126]', '')
  st.summary = text:sub(1, MAX_SUMMARY)
  return st
end

---------------------------------------------------------------------------------------------
-- Readiness and events (game thread, every update)
---------------------------------------------------------------------------------------------

local DECISION = { [PHASE.blind_select] = true, [PHASE.hand] = true, [PHASE.round_eval] = true,
                   [PHASE.shop] = true, [PHASE.pack] = true, [PHASE.lost] = true, [PHASE.won] = true }

local function watch()
  local g = G.GAME
  if not g or G.STAGE ~= G.STAGES.RUN or not VG.prev then return end
  local p = VG.prev
  local cur = { ante = num(g.round_resets.ante), hands_played = num(g.hands_played), state = G.STATE,
                won = g.won and true or false, chips = num(g.chips), round = num(g.round) }
  if cur.hands_played > p.hands_played then
    event('hand_played', { hand = tostring(g.last_hand_played or ''), chips = cur.chips })
  end
  if cur.state == G.STATES.ROUND_EVAL and p.state ~= G.STATES.ROUND_EVAL then
    event('blind_defeated', { blind = g.blind and g.blind.config.blind.key or '', ante = cur.ante, round = cur.round })
  end
  if cur.ante > p.ante then event('ante_reached', { ante = cur.ante }) end
  if cur.state == G.STATES.GAME_OVER and p.state ~= G.STATES.GAME_OVER then
    event('game_over', { ante = cur.ante, round = cur.round })
  end
  if cur.won and not p.won then event('run_won', { ante = cur.ante }) end
  VG.prev = cur
end

local function update_ready()
  local phase = current_phase()
  if DECISION[phase] and (phase == PHASE.lost or phase == PHASE.won or game_idle()) then
    VG.stable = VG.stable + 1
  else
    VG.stable = 0
  end
  VG.ready = VG.stable >= STABLE_FRAMES and VG.pending == nil and VG.job == nil
end

---------------------------------------------------------------------------------------------
-- Actions (the player's own button callbacks)
---------------------------------------------------------------------------------------------

local function release_inputs()
  VG.pending = nil
  if G.hand and G.hand.highlighted and #G.hand.highlighted > 0 and G.STATE == G.STATES.SELECTING_HAND then
    G.hand:unhighlight_all()
  end
end

-- A mask with any card set replaces the selection; an all-zero mask keeps the cards already
-- selected with `toggle`.
local function select_cards(mask)
  local picked = {}
  if type(mask) == 'table' then
    for i = 1, math.min(#mask, #G.hand.cards) do
      if num(mask[i]) ~= 0 then picked[#picked + 1] = G.hand.cards[i] end
    end
  end
  if #picked == 0 then return #G.hand.highlighted end
  G.hand:unhighlight_all()
  for _, card in ipairs(picked) do G.hand:add_to_highlighted(card, true) end
  return #picked
end

local function nth(area, index)
  if not area or not area.cards then return nil end
  return area.cards[index + 1]
end

local ACT = {}
function ACT.noop() return true end

function ACT.select_blind()
  if current_phase() ~= PHASE.blind_select then return false, 'not choosing a blind' end
  local opt = G.blind_select_opts[string.lower(G.GAME.blind_on_deck)]
  local btn = opt and opt:get_UIE_by_ID('select_blind_button')
  if not btn then return false, 'no select button' end
  G.FUNCS.select_blind(btn)
  return true
end

function ACT.skip_blind()
  if current_phase() ~= PHASE.blind_select then return false, 'not choosing a blind' end
  if G.GAME.blind_on_deck == 'Boss' then return false, 'the boss blind cannot be skipped' end
  local opt = G.blind_select_opts[string.lower(G.GAME.blind_on_deck)]
  if not opt or not opt:get_UIE_by_ID('tag_container') then return false, 'no skip tag' end
  G.FUNCS.skip_blind({ UIBox = opt, config = {} })
  return true
end

function ACT.reroll_boss()
  if current_phase() ~= PHASE.blind_select then return false, 'not choosing a blind' end
  local g = G.GAME
  if not (can_afford(10) and (g.used_vouchers.v_retcon or (g.used_vouchers.v_directors_cut and not g.round_resets.boss_rerolled))) then
    return false, 'boss reroll needs Director\'s Cut or Retcon and $10'
  end
  G.FUNCS.reroll_boss({ config = {} })
  return true
end

local function play_or_discard(action, discard)
  if current_phase() ~= PHASE.hand then return false, 'not selecting a hand' end
  local n = select_cards(action.cards)
  if n < 1 then return false, 'select at least one card' end
  if n > (G.hand.config.highlighted_limit or 5) then G.hand:unhighlight_all(); return false, 'too many cards selected' end
  if discard then
    if G.GAME.current_round.discards_left <= 0 then G.hand:unhighlight_all(); return false, 'no discards left' end
    G.FUNCS.discard_cards_from_highlighted({ config = {} })
  else
    if G.GAME.blind.block_play then G.hand:unhighlight_all(); return false, 'the blind blocks this play' end
    G.FUNCS.play_cards_from_highlighted({ config = {} })
  end
  return true
end
function ACT.play(a) return play_or_discard(a, false) end
function ACT.discard(a) return play_or_discard(a, true) end

local function use_consumable(card, action)
  if G.hand and G.STATE ~= G.STATES.SHOP then
    if G.hand.cards and #G.hand.cards > 0 then select_cards(action.cards) end
  end
  if not card:can_use_consumeable() then
    if G.hand and G.hand.highlighted and #G.hand.highlighted > 0 and G.STATE == G.STATES.SELECTING_HAND then G.hand:unhighlight_all() end
    return false, 'cannot use that card now (targets?)'
  end
  G.FUNCS.use_card({ config = { ref_table = card } })
  return true
end

function ACT.use(a)
  local phase = current_phase()
  if phase == PHASE.busy or phase == PHASE.lost or phase == PHASE.won or phase == PHASE.round_eval then return false, 'cannot use cards now' end
  local card = nth(G.consumeables, a.index)
  if not card then return false, 'no consumable in that slot' end
  return use_consumable(card, a)
end

local function sell(area, index)
  local phase = current_phase()
  if phase == PHASE.busy or phase == PHASE.lost or phase == PHASE.won then return false, 'cannot sell now' end
  local card = nth(area, index)
  if not card then return false, 'nothing in that slot' end
  if not card:can_sell_card() then return false, 'that card cannot be sold' end
  G.FUNCS.sell_card({ config = { ref_table = card } })
  return true
end
function ACT.sell_joker(a) return sell(G.jokers, a.index) end
function ACT.sell_consumable(a) return sell(G.consumeables, a.index) end

local function move(area, from, to)
  local phase = current_phase()
  if phase == PHASE.busy or phase == PHASE.lost or phase == PHASE.won then return false, 'cannot rearrange now' end
  if not area or not area.cards[from + 1] then return false, 'nothing in that slot' end
  if to + 1 > #area.cards then return false, 'target slot is empty' end
  if from == to then return false, 'same slot' end
  local card = table.remove(area.cards, from + 1)
  table.insert(area.cards, to + 1, card)
  area:set_ranks()
  area:align_cards()
  return true
end
function ACT.move_joker(a) return move(G.jokers, a.index, a.target) end
function ACT.move_hand(a)
  if current_phase() ~= PHASE.hand then return false, 'not selecting a hand' end
  return move(G.hand, a.index, a.target)
end

function ACT.cash_out()
  if current_phase() ~= PHASE.round_eval then return false, 'not at the round summary' end
  G.FUNCS.cash_out(cash_out_button())
  return true
end

local function buy(a, and_use)
  if current_phase() ~= PHASE.shop then return false, 'not in the shop' end
  local card = nth(G.shop_jokers, a.index)
  if not card then return false, 'no card in that shop slot' end
  if not can_afford(card.cost) then return false, 'not enough money' end
  if and_use then
    if not card.ability.consumeable or not card:can_use_consumeable() then return false, 'that card cannot be used now' end
  elseif not has_room(card) then
    return false, 'no room'
  end
  G.FUNCS.buy_from_shop({ config = { ref_table = card, id = and_use and 'buy_and_use' or 'buy' } })
  return true
end
function ACT.buy(a) return buy(a, false) end
function ACT.buy_and_use(a) return buy(a, true) end

function ACT.redeem(a)
  if current_phase() ~= PHASE.shop then return false, 'not in the shop' end
  local card = nth(G.shop_vouchers, a.index)
  if not card then return false, 'no voucher in that slot' end
  if not can_afford(card.cost) then return false, 'not enough money' end
  G.FUNCS.use_card({ config = { ref_table = card } })
  return true
end

function ACT.open(a)
  if current_phase() ~= PHASE.shop then return false, 'not in the shop' end
  local card = nth(G.shop_booster, a.index)
  if not card then return false, 'no booster in that slot' end
  if card.cost > 0 and not can_afford(card.cost) then return false, 'not enough money' end
  G.FUNCS.use_card({ config = { ref_table = card } })
  return true
end

function ACT.reroll()
  if current_phase() ~= PHASE.shop then return false, 'not in the shop' end
  local cost = G.GAME.current_round.reroll_cost
  if cost ~= 0 and not can_afford(cost) then return false, 'not enough money' end
  G.FUNCS.reroll_shop()
  return true
end

function ACT.end_shop()
  if current_phase() ~= PHASE.shop then return false, 'not in the shop' end
  G.FUNCS.toggle_shop()
  return true
end

function ACT.pick(a)
  if current_phase() ~= PHASE.pack then return false, 'no pack open' end
  local card = nth(G.pack_cards, a.index)
  if not card then return false, 'no card in that pack slot' end
  if card.ability.set == 'Joker' then
    if not has_room(card) then return false, 'no joker slot free' end
    G.FUNCS.use_card({ config = { ref_table = card } })
    return true
  end
  if card.ability.consumeable then return use_consumable(card, a) end
  G.FUNCS.use_card({ config = { ref_table = card } })
  return true
end

function ACT.toggle(a)
  local phase = current_phase()
  if phase ~= PHASE.hand and phase ~= PHASE.pack then return false, 'no hand to select from' end
  local card = nth(G.hand, a.target)
  if not card then return false, 'no card in that hand slot' end
  if card.highlighted then G.hand:remove_from_highlighted(card); return true end
  if #G.hand.highlighted >= (G.hand.config.highlighted_limit or 5) then return false, 'the selection is full' end
  G.hand:add_to_highlighted(card, true)
  return true
end

function ACT.skip_pack()
  if current_phase() ~= PHASE.pack then return false, 'no pack open' end
  G.FUNCS.skip_booster()
  return true
end

local function apply_pending()
  local p = VG.pending
  if not p then return end
  VG.pending = nil
  local a = p.action or {}
  local kind
  if not is_null(a.move) then
    local m = MOVES[int(a.move) + 1]
    if m then kind, a.index, a.target = m.kind, m.index, m.target end
  else
    kind = KINDS[int(a.kind) + 1]
    a.index, a.target = int(a.index), int(a.target)
  end
  local ok, why
  if not kind then ok, why = false, 'unknown action kind'
  else
    local success, r1, r2 = pcall(ACT[kind], a)
    if success then ok, why = r1, r2 else ok, why = false, 'error: ' .. tostring(r1); log(why) end
  end
  VG.last_ok = ok and 1 or 0
  VG.last_reason = ok and '' or tostring(why or '')
  if not ok then event('invalid_action', { kind = kind or tostring(a.kind), reason = VG.last_reason }) end
  VG.applied = p.seq
  VG.stable = 0
end

---------------------------------------------------------------------------------------------
-- Reset: build the run that the options describe
---------------------------------------------------------------------------------------------

local OPTION_KEYS = {
  seed = true, deck = true, stake = true, jokers = true, consumables = true, vouchers = true,
  tags = true, modifiers = true, rules = true, banned = true, deck_cards = true, deck_filter = true,
  ante = true, win_ante = true, bosses = true, hand_levels = true, game_speed = true, unlock_all = true,
  speed = true,
}
local MAX_GAMESPEED = 64

local ORIGINAL_UNLOCKS = nil
local function set_unlock_all(on)
  if not ORIGINAL_UNLOCKS then
    ORIGINAL_UNLOCKS = { centers = {}, blinds = {}, tags = {} }
    for k, v in pairs(G.P_CENTERS) do ORIGINAL_UNLOCKS.centers[k] = { v.unlocked, v.discovered } end
    for k, v in pairs(G.P_BLINDS) do ORIGINAL_UNLOCKS.blinds[k] = { v.unlocked, v.discovered } end
    for k, v in pairs(G.P_TAGS) do ORIGINAL_UNLOCKS.tags[k] = { v.unlocked, v.discovered } end
  end
  for name, t in pairs({ centers = G.P_CENTERS, blinds = G.P_BLINDS, tags = G.P_TAGS }) do
    for k, v in pairs(t) do
      local o = ORIGINAL_UNLOCKS[name][k]
      if on then v.unlocked, v.discovered = true, true
      elseif o then v.unlocked, v.discovered = o[1], o[2] end
    end
  end
end

local function need_center(key, sets, what)
  local c = G.P_CENTERS[key]
  if not c then error('unknown ' .. what .. ' ' .. tostring(key), 0) end
  if sets and not sets[c.set] then error(tostring(key) .. ' is not a ' .. what, 0) end
  return c
end

local function list_of(v) if is_null(v) then return {} end; return v end

local function wait_for(cond, timeout, what)
  local deadline = now() + timeout
  while not cond() do
    if now() > deadline then error('timed out waiting for ' .. what, 0) end
    coroutine.yield()
  end
end

local function wait_idle(timeout, what)
  local n = 0
  wait_for(function()
    if game_idle() and DECISION[current_phase()] then n = n + 1 else n = 0 end
    return n >= STABLE_FRAMES
  end, timeout, what)
end

local function fingerprint()
  local g = G.GAME
  local parts = { tostring(g.pseudorandom.seed), tostring(g.selected_back_key and g.selected_back_key.key), tostring(g.stake),
    tostring(g.dollars), tostring(g.round_resets.ante), tostring(g.win_ante), tostring(g.round_resets.hands),
    tostring(g.round_resets.discards), tostring(G.hand.config.card_limit), tostring(G.jokers.config.card_limit),
    tostring(G.consumeables.config.card_limit), tostring(g.round_resets.blind_choices.Boss) }
  for _, area in ipairs({ G.jokers, G.consumeables, G.deck }) do
    for _, c in ipairs(area.cards) do
      parts[#parts + 1] = table.concat(card_row(c), ',')
    end
    parts[#parts + 1] = '|'
  end
  local vs = {}
  for k in pairs(g.used_vouchers) do vs[#vs + 1] = k end
  table.sort(vs)
  parts[#parts + 1] = table.concat(vs, ',')
  for _, t in ipairs(g.tags or {}) do parts[#parts + 1] = t.key end
  local s = table.concat(parts, ';')
  local h1, h2 = 5381, 52711
  for i = 1, #s do
    local b = s:byte(i)
    h1 = (h1 * 33 + b) % 4294967296
    h2 = (h2 * 31 + b) % 4294967296
  end
  return string.format('%08x%08x', h1, h2)
end

local function reset(seed, opts)
  for k in pairs(opts) do
    if not OPTION_KEYS[k] then error('unknown reset option ' .. tostring(k), 0) end
  end
  if type(opts.seed) ~= 'string' or #opts.seed < 1 then error('options.seed must be a seed string', 0) end
  local back = need_center(opts.deck, { Back = true }, 'deck')
  local stake = int(opts.stake)
  if stake < 1 or stake > #G.P_CENTER_POOLS.Stake then error('stake must be 1..' .. #G.P_CENTER_POOLS.Stake, 0) end
  local jokers, consumables, vouchers, tags = list_of(opts.jokers), list_of(opts.consumables), list_of(opts.vouchers), list_of(opts.tags)
  for _, j in ipairs(jokers) do need_center(j.key, { Joker = true }, 'joker') end
  for _, c in ipairs(consumables) do need_center(c.key, { Tarot = true, Planet = true, Spectral = true }, 'consumable') end
  for _, v in ipairs(vouchers) do need_center(v, { Voucher = true }, 'voucher') end
  for _, t in ipairs(tags) do if not G.P_TAGS[t] then error('unknown tag ' .. tostring(t), 0) end end
  local hand_levels = is_null(opts.hand_levels) and {} or opts.hand_levels
  for name in pairs(hand_levels) do
    if not ids().hands[name] then error('unknown poker hand ' .. tostring(name), 0) end
  end
  local bosses = is_null(opts.bosses) and {} or opts.bosses
  for _, key in pairs(bosses) do
    if not G.P_BLINDS[key] or not G.P_BLINDS[key].boss then error('unknown boss blind ' .. tostring(key), 0) end
  end

  -- Wait for the game to finish booting (splash -> main menu) or for the current run.
  wait_for(function() return (G.STATE == G.STATES.MENU and G.MAIN_MENU_UI) or G.STAGE == G.STAGES.RUN end, 120, 'the main menu')
  wait_for(function() return not G.screenwipe end, 30, 'the screen wipe')
  release_inputs()

  set_unlock_all(opts.unlock_all ~= false)
  -- Animation speed: the task's game_speed times VidyaGym's training speedup (options.speed,
  -- default 1). Every animation and event timer in Balatro scales with GAMESPEED.
  local speed = is_null(opts.speed) and 1 or num(opts.speed)
  if speed <= 0 then error('options.speed must be positive', 0) end
  local base = num(opts.game_speed) > 0 and num(opts.game_speed) or 4
  G.SETTINGS.GAMESPEED = math.min(MAX_GAMESPEED, base * speed)
  G.SETTINGS.tutorial_complete = true
  if G.SETTINGS.tutorial_progress then
    G.SETTINGS.tutorial_progress.forced_shop, G.SETTINGS.tutorial_progress.forced_voucher = nil, nil
    G.SETTINGS.tutorial_progress.forced_tags, G.SETTINGS.tutorial_progress.hold_parts = nil, nil
  end

  -- The run, as a challenge table (the game's own way to describe a custom start).
  local ch = { name = 'VidyaGym', rules = { custom = {}, modifiers = {} }, jokers = {}, consumeables = {}, vouchers = {},
               deck = { type = back.name }, restrictions = { banned_cards = {}, banned_tags = {}, banned_other = {} } }
  for k, v in pairs(is_null(opts.modifiers) and {} or opts.modifiers) do
    ch.rules.modifiers[#ch.rules.modifiers + 1] = { id = k, value = v }
  end
  for _, r in ipairs(list_of(opts.rules)) do
    ch.rules.custom[#ch.rules.custom + 1] = { id = r.id, value = not is_null(r.value) and r.value or nil }
  end
  for _, v in ipairs(vouchers) do ch.vouchers[#ch.vouchers + 1] = { id = v } end
  for _, key in ipairs(list_of(opts.banned)) do
    if G.P_TAGS[key] then ch.restrictions.banned_tags[#ch.restrictions.banned_tags + 1] = { id = key }
    elseif G.P_BLINDS[key] then ch.restrictions.banned_other[#ch.restrictions.banned_other + 1] = { id = key, type = 'blind' }
    elseif G.P_CENTERS[key] then ch.restrictions.banned_cards[#ch.restrictions.banned_cards + 1] = { id = key }
    else error('unknown banned key ' .. tostring(key), 0) end
  end
  if not is_null(opts.deck_cards) then
    ch.deck.cards = {}
    for _, c in ipairs(opts.deck_cards) do
      if not G.P_CARDS[c.s .. '_' .. c.r] then error('unknown playing card ' .. tostring(c.s) .. '_' .. tostring(c.r), 0) end
      if not is_null(c.e) then need_center(c.e, { Enhanced = true }, 'enhancement') end
      ch.deck.cards[#ch.deck.cards + 1] = { s = c.s, r = c.r, e = not is_null(c.e) and c.e or nil,
        d = not is_null(c.d) and c.d or nil, g = not is_null(c.g) and c.g or nil }
    end
  elseif not is_null(opts.deck_filter) then
    local f = opts.deck_filter
    local function set_of(list)
      if is_null(list) then return nil end
      local s = {}
      for _, x in ipairs(list) do s[x] = true end
      return s
    end
    ch.deck.yes_ranks, ch.deck.no_ranks = set_of(f.yes_ranks), set_of(f.no_ranks)
    ch.deck.yes_suits, ch.deck.no_suits = set_of(f.yes_suits), set_of(f.no_suits)
    if not is_null(f.enhancement) then need_center(f.enhancement, { Enhanced = true }, 'enhancement'); ch.deck.enhancement = f.enhancement end
    if not is_null(f.edition) then ch.deck.edition = f.edition end
    if not is_null(f.seal) then ch.deck.gold_seal = f.seal end
  end

  -- Starting ante, win ante and prescribed bosses go in through the fresh game object.
  local ante = math.max(1, int(opts.ante))
  local win_ante = math.max(1, int(opts.win_ante))
  -- init_game_object stays patched only while start_run runs.
  local orig_init, orig_start = Game.init_game_object, Game.start_run
  local patched_init = function(self)
    local g = orig_init(self)
    g.win_ante = win_ante
    g.round_resets.ante, g.round_resets.blind_ante = ante, ante
    g.perscribed_bosses = {}
    for a, key in pairs(bosses) do g.perscribed_bosses[tonumber(a)] = key end
    return g
  end
  Game.start_run = function(self, args)
    Game.init_game_object = patched_init
    local ok, err = pcall(orig_start, self, args)
    Game.init_game_object, Game.start_run = orig_init, orig_start
    if not ok then error(err, 0) end
  end

  if G.OVERLAY_MENU then G.FUNCS.exit_overlay_menu() end
  G.SETTINGS.paused = false
  local started_at = now()
  G.FUNCS.start_run(nil, { stake = stake, seed = opts.seed, challenge = ch })
  wait_for(function() return Game.start_run == orig_start end, 30, 'the run to start')
  wait_for(function() return G.STAGE == G.STAGES.RUN and G.GAME and G.jokers and G.STATE == G.STATES.BLIND_SELECT end, 60, 'blind select')
  wait_idle(60, 'the run to settle')

  -- Things the challenge table cannot say: stickers, consumables, tags, hand levels.
  for i, j in ipairs(jokers) do
    local card = add_joker(j.key, not is_null(j.edition) and j.edition or nil, true)
    if j.eternal then card:set_eternal(true) end
    if j.perishable then card:set_perishable(true) end
    if j.rental then card:set_rental(true) end
    if j.pinned then card.pinned = true end
  end
  for _, c in ipairs(consumables) do add_joker(c.key, not is_null(c.edition) and c.edition or nil, true) end
  for _, t in ipairs(tags) do add_tag(Tag(t)) end
  for name, n in pairs(hand_levels) do
    if int(n) ~= 0 then level_up_hand(nil, name, true, int(n)) end
  end
  if #tags > 0 then
    for _, t in ipairs(G.GAME.tags) do t:apply_to_run({ type = 'immediate' }) end
    for _, t in ipairs(G.GAME.tags) do if t:apply_to_run({ type = 'new_blind_choice' }) then break end end
  end
  wait_idle(60, 'the start state to settle')
  log(string.format('run built in %.2fs', now() - started_at))

  VG.built = opts
  return true
end

local function started()
  VG.epoch = VG.epoch + 1
  VG.applied = nil
  VG.pending = nil
  VG.events = {}
  VG.event_seq = -1
  VG.last_ok, VG.last_reason = 1, ''
  local g = G.GAME
  VG.prev = { ante = num(g.round_resets.ante), hands_played = num(g.hands_played), state = G.STATE,
              won = g.won and true or false, chips = num(g.chips), round = num(g.round) }
  local applied = {}
  for k, v in pairs(VG.built or {}) do applied[k] = v end
  applied.seed = g.pseudorandom.seed
  applied.game_speed_effective = G.SETTINGS.GAMESPEED
  return { epoch = VG.epoch, tick = VG.frames, fingerprint = fingerprint(), state = snapshot_state(),
           info = { built = applied, game_seed = g.pseudorandom.seed, deck = g.selected_back_key and g.selected_back_key.key,
                    boss = g.round_resets.blind_choices.Boss } }
end

---------------------------------------------------------------------------------------------
-- Protocol
---------------------------------------------------------------------------------------------

local function hello()
  return {
    protocol = PROTOCOL, game = 'balatro', game_version = G.VERSION or '?', bridge_version = BRIDGE_VERSION,
    capabilities = { reset = 'construct', events_lossless = true, deterministic = false, seeded_reset = true, snapshot = false,
                     ready = true, frame_times = true, timescale = true },
    moves = #MOVES,
  }
end

local function observe()
  local t = now()
  local events = json.array()
  for _, e in ipairs(VG.events) do
    events[#events + 1] = { seq = e.seq, kind = e.kind, tick = e.tick, payload = e.payload, age_ms = (t - e.at) * 1000 }
  end
  VG.events = {}
  return { epoch = VG.epoch, seq = VG.applied == nil and json.null or VG.applied, tick = VG.frames, state = snapshot_state(),
           events = events, ready = VG.ready, frame_interval_ms = VG.frame_ms, frames = VG.frames,
           info = { game_state = G.STATE, idle = G.E_MANAGER and game_idle() or false, stable = VG.stable } }
end

local function send(reply)
  if not VG.client then return end
  local ok, s = pcall(json.encode, reply)
  if not ok then s = json.encode({ error = 'encode failed: ' .. tostring(s) }) end
  VG.client:settimeout(5)
  local sent, err = VG.client:send(s .. '\n')
  VG.client:settimeout(0)
  if not sent then log('send failed: ' .. tostring(err)) end
end

local function dispatch(req)
  local cmd = req.cmd
  if cmd == 'hello' then return hello() end
  if cmd == 'observe' then
    -- An act still waiting for the next frame (a hitch): reply once it is applied, so the
    -- observation is never stale. update() flushes the deferred reply.
    if VG.pending then VG.observe_until = now() + OBSERVE_WAIT_S; return nil end
    return observe()
  end
  if cmd == 'act' then
    if type(req.action) ~= 'table' then return { error = 'act needs an action object' } end
    VG.pending = { seq = req.seq, action = req.action }
    VG.ready = false
    VG.stable = 0
    return { seq = req.seq }
  end
  if cmd == 'reset' then
    local opts = is_null(req.options) and {} or req.options
    VG.job = coroutine.create(function()
      reset(req.seed, opts)
      return started()
    end)
    return nil  -- deferred
  end
  if cmd == 'catalog' then return catalog() end
  if cmd == 'close' then release_inputs(); return { ok = true } end
  if cmd == 'snapshot' or cmd == 'restore' then return { error = cmd .. ' is not supported' } end
  return { error = 'unknown cmd ' .. tostring(cmd) }
end

local function handle_line(line)
  local ok, req = pcall(json.decode, line)
  if not ok or type(req) ~= 'table' then
    log('protocol error: ' .. tostring(req))
    send({ error = 'bad request: ' .. tostring(req) })
    return
  end
  local ok2, reply = pcall(dispatch, req)
  if not ok2 then
    log('error in ' .. tostring(req.cmd) .. ': ' .. tostring(reply))
    send({ error = tostring(reply) })
  elseif reply ~= nil then
    send(reply)
  end
end

local function run_job()
  if not VG.job then return end
  local ok, result = coroutine.resume(VG.job)
  if not ok then
    VG.job = nil
    log('reset failed: ' .. tostring(result))
    send({ error = 'reset failed: ' .. tostring(result) })
  elseif coroutine.status(VG.job) == 'dead' then
    VG.job = nil
    send(result)
  end
end

local function serve()
  if not VG.server then return end
  if not VG.client then
    local c = VG.server:accept()
    if c then
      c:settimeout(0)
      pcall(function() c:setoption('tcp-nodelay', true) end)
      VG.client, VG.buf = c, ''
      log('client connected')
    end
  end
  while VG.client and not VG.job and not VG.observe_until do
    local line, err, partial = VG.client:receive('*l')
    if line then
      handle_line(VG.buf .. line)
      VG.buf = ''
    else
      if partial and #partial > 0 then VG.buf = VG.buf .. partial end
      if err == 'closed' then
        log('client disconnected')
        VG.client:close()
        VG.client = nil
        VG.observe_until = nil
        release_inputs()
      end
      break
    end
  end
end

local function start_server()
  local socket = require('socket')
  local port = tonumber(os.getenv('VIDYAGYM_BRIDGE_PORT') or '') or 7796
  local server, err = socket.bind('127.0.0.1', port)
  if not server then log('cannot listen on port ' .. port .. ': ' .. tostring(err)); return end
  server:settimeout(0)
  VG.server = server
  log('bridge listening on 127.0.0.1:' .. port)
end

---------------------------------------------------------------------------------------------
-- Hooks into the game
---------------------------------------------------------------------------------------------

local function after_start_up()
  -- Never write the user's profile, settings or run save while the bridge runs.
  G.SAVE_MANAGER.channel = { push = function() end, clear = function() end }
  compress_and_save = function() end
  G.F_NO_ACHIEVEMENTS = true
  G.SETTINGS.tutorial_complete = true
  if G.SETTINGS.SOUND then G.SETTINGS.SOUND.volume = 0 end
  -- Windowed at the size VidyaGym asked for (in memory only).
  local w, h = tonumber(os.getenv('VIDYAGYM_WIDTH') or ''), tonumber(os.getenv('VIDYAGYM_HEIGHT') or '')
  if w and h then
    G.SETTINGS.WINDOW.screenmode = 'Windowed'
    love.window.updateMode(w, h, { fullscreen = false, resizable = true, vsync = G.SETTINGS.WINDOW.vsync or 1,
                                   highdpi = love.system.getOS() == 'OS X', centered = true })
    love.resize(love.graphics.getWidth(), love.graphics.getHeight())
  end
  -- The port opens from love.update once the main menu has been up for LIVE_FRAMES frames, so
  -- nothing connects (or resets) while the game is still booting.
  VG.want_server, VG.live_frames = true, 0
end

local function open_when_live()
  if VG.server or not VG.want_server then return end
  local live = G.STAGE == G.STAGES.MAIN_MENU and G.STATE == G.STATES.MENU and G.MAIN_MENU_UI and not G.screenwipe
  VG.live_frames = live and VG.live_frames + 1 or 0
  if VG.live_frames >= LIVE_FRAMES then start_server() end
end

local function flush_observe()
  if not VG.observe_until then return end
  if VG.pending == nil or now() > VG.observe_until then
    VG.observe_until = nil
    send(observe())
  end
end

local orig_start_up = Game.start_up
function Game:start_up()
  orig_start_up(self)
  local ok, err = pcall(after_start_up)
  if not ok then log('start-up hook failed: ' .. tostring(err)) end
end

local orig_update = love.update
function love.update(dt)
  orig_update(dt)
  VG.frames = VG.frames + 1
  VG.frame_ms = VG.frame_ms * 0.9 + dt * 1000 * 0.1
  local ok, err = pcall(function()
    open_when_live()
    run_job()
    apply_pending()
    watch()
    update_ready()
    flush_observe()
    serve()
  end)
  if not ok then log('update hook error: ' .. tostring(err)) end
end
