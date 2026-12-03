-- VidyaGym Dota 2 bridge, game side (server VScript of the vidyagym_dota2 custom game).
--
-- The host helper (bridge/server.py) talks to this script through the game console
-- (-netconport): it sends console commands registered below and reads the lines this
-- script prints. Every line this script prints for the helper starts with "VG".
--
--   vg_set / vg_add / vg_go  task settings for the next match (sent once per map load)
--   vg_act <seq> <order>   issue one unit order for the controlled hero
--   vg_obs <req>           print the current state as "VGS <req> key=v,v|key=..."
--
-- The script holds no task data: hero, opponent, difficulty, spawns, items and the skill
-- build all arrive with vg_set / vg_add.

if VidyaGym == nil then
  VidyaGym = class({})
end

local TEAM = DOTA_TEAM_GOODGUYS
local ENEMY_TEAM = DOTA_TEAM_BADGUYS
local MAX_UNITS = 16
local UNIT_RADIUS = 1600
local MOVE_STEP = 300
local MID_LANE_HALF_WIDTH = 1500
local CHUNK = 700

-- order ids: 0 noop, 1 stop, 2..9 move N NE E SE S SW W NW, 10..25 attack unit slot,
-- 26..29 cast ability slot 1..4 (no-target abilities, from vg_add abilities)
local ORDER_STOP, ORDER_MOVE0, ORDER_ATTACK0, ORDER_CAST0 = 1, 2, 10, 26
local DIRS = {
  {0, 1}, {0.7071, 0.7071}, {1, 0}, {0.7071, -0.7071},
  {0, -1}, {-0.7071, -0.7071}, {-1, 0}, {-0.7071, 0.7071},
}

local function vgprint(line)
  print(line)
end

local function split(text, sep)
  local out = {}
  if text == nil or text == "" then return out end
  for part in string.gmatch(text, "([^" .. sep .. "]+)") do
    table.insert(out, part)
  end
  return out
end

local function num(v)
  if v == nil then return "0" end
  if v == true then return "1" end
  if v == false then return "0" end
  if math.floor(v) == v and math.abs(v) < 1e9 then
    return string.format("%d", v)
  end
  return string.format("%.2f", v)
end

local function row(values)
  local parts = {}
  for i, v in ipairs(values) do parts[i] = num(v) end
  return table.concat(parts, ",")
end

function Precache(context)
end

function Activate()
  GameRules.VidyaGym = VidyaGym()
  GameRules.VidyaGym:Init()
end

function VidyaGym:Init()
  self.config = nil
  self.seq = -1
  self.events = {}
  self.event_seq = 0
  self.slots = {}
  self.started = false
  self.bot_added = false
  self.build_index = 1

  GameRules:SetCustomGameTeamMaxPlayers(DOTA_TEAM_GOODGUYS, 1)
  GameRules:SetCustomGameTeamMaxPlayers(DOTA_TEAM_BADGUYS, 1)
  GameRules:SetCustomGameSetupAutoLaunchDelay(3600)
  GameRules:LockCustomGameSetupTeamAssignment(true)
  GameRules:SetSameHeroSelectionEnabled(true)
  GameRules:SetHeroSelectionTime(30)
  GameRules:SetStrategyTime(0)
  GameRules:SetShowcaseTime(0)
  GameRules:SetPostGameTime(3600)
  GameRules:SetUseUniversalShopMode(false)

  local mode = GameRules:GetGameModeEntity()
  mode:SetBotThinkingEnabled(true)
  mode:SetBotsInLateGame(false)
  mode:SetBotsAlwaysPushWithHuman(false)
  mode:SetAnnouncerDisabled(true)
  mode:SetDaynightCycleDisabled(false)
  mode:SetThink("OnThink", self, "VidyaGymThink", 0.1)

  ListenToGameEvent("game_rules_state_change", Dynamic_Wrap(VidyaGym, "OnStateChange"), self)
  ListenToGameEvent("npc_spawned", Dynamic_Wrap(VidyaGym, "OnSpawned"), self)
  ListenToGameEvent("entity_killed", Dynamic_Wrap(VidyaGym, "OnKilled"), self)

  Convars:RegisterCommand("vg_set", function(_, k, v) self:OnSet(k, v) end, "VidyaGym task setting", 0)
  Convars:RegisterCommand("vg_add", function(_, k, v) self:OnSet(k, v) end, "VidyaGym task list setting", 0)
  Convars:RegisterCommand("vg_go", function(_, tag) self:OnGo(tag) end, "VidyaGym apply settings", 0)
  Convars:RegisterCommand("vg_act", function(_, seq, order) self:OnAct(tonumber(seq), tonumber(order)) end, "VidyaGym action", 0)
  Convars:RegisterCommand("vg_obs", function(_, req) self:OnObserve(req) end, "VidyaGym observe", 0)
  Convars:RegisterCommand("vg_status", function(_) self:PrintStatus() end, "VidyaGym status", 0)
  vgprint("VGREADY")
end

function VidyaGym:PrintStatus()
  local hero = self:Hero()
  vgprint("VGSTATUS state=" .. tostring(GameRules:State_Get()) .. " config=" .. tostring(self.config ~= nil)
    .. " started=" .. tostring(self.started) .. " hero=" .. tostring(hero ~= nil)
    .. " enemy=" .. tostring(self:EnemyHero() ~= nil) .. " t=" .. num(GameRules:GetDOTATime(false, false)))
end

-- Settings arrive one value per command (the console passes only a few arguments):
--   vg_set <key> <value>   hero, opponent, difficulty, spawn_x, spawn_y, enemy_spawn_x,
--                          enemy_spawn_y, pregame, remove_neutrals, side_lanes, auto_attack
--   vg_add <key> <value>   list values: abilities (action slots 1..4), build, items
--   vg_go <tag>            apply them; <tag> is echoed back so the helper can match replies
local REQUIRED = {"hero", "opponent", "difficulty", "spawn_x", "spawn_y", "enemy_spawn_x", "enemy_spawn_y", "pregame"}
local LISTS = {abilities = true, build = true, items = true}

function VidyaGym:OnSet(key, value)
  if key == nil or value == nil then return end
  self.pending = self.pending or {abilities = {}, build = {}, items = {}}
  if LISTS[key] then
    table.insert(self.pending[key], value)
  else
    self.pending[key] = value
  end
end

function VidyaGym:OnGo(tag)
  local cfg = self.pending or {}
  self.pending = nil
  for _, k in ipairs(REQUIRED) do
    if cfg[k] == nil then
      vgprint("VGERROR " .. tostring(tag) .. " config missing " .. k)
      return
    end
  end
  if #cfg.abilities ~= 4 then
    vgprint("VGERROR " .. tostring(tag) .. " config needs 4 abilities")
    return
  end
  cfg.spawn = {cfg.spawn_x, cfg.spawn_y}
  cfg.enemy_spawn = {cfg.enemy_spawn_x, cfg.enemy_spawn_y}
  cfg.remove_neutrals = cfg.remove_neutrals == "1"
  cfg.side_lanes = cfg.side_lanes == "1"
  cfg.auto_attack = cfg.auto_attack == "1"
  cfg.tag = tag
  self.config = cfg
  GameRules:GetGameModeEntity():SetCustomGameForceHero(cfg.hero)
  GameRules:SetPreGameTime(tonumber(cfg.pregame))
  GameRules:SetCustomGameSetupAutoLaunchDelay(0)
  if GameRules:State_Get() == DOTA_GAMERULES_STATE_CUSTOM_GAME_SETUP then
    GameRules:FinishCustomGameSetup()
  end
  vgprint("VGCONFIG " .. tag)
end

function VidyaGym:OnStateChange()
  local state = GameRules:State_Get()
  vgprint("VGSTATE_CHANGE " .. tostring(state))
  if state == DOTA_GAMERULES_STATE_CUSTOM_GAME_SETUP and self.config ~= nil then
    GameRules:FinishCustomGameSetup()
  end
  if state == DOTA_GAMERULES_STATE_PRE_GAME and not self.bot_added and self.config ~= nil then
    self.bot_added = true
    local ok = Tutorial:AddBot(self.config.opponent, "mid", self.config.difficulty, false)
    vgprint("VGBOT " .. tostring(ok))
  end
end

function VidyaGym:Hero()
  return PlayerResource:GetSelectedHeroEntity(0)
end

function VidyaGym:EnemyHero()
  for _, h in pairs(HeroList:GetAllHeroes()) do
    if h:GetTeamNumber() == ENEMY_TEAM and h:IsRealHero() then return h end
  end
  return nil
end

function VidyaGym:IsLaneCreep(unit)
  local cls = unit:GetClassname()
  return cls == "npc_dota_creep_lane" or cls == "npc_dota_creep_siege"
end

function VidyaGym:OnSpawned(keys)
  local unit = EntIndexToHScript(keys.entindex)
  if unit == nil or self.config == nil then return end
  local remove = false
  if self:IsLaneCreep(unit) and not self.config.side_lanes then
    local p = unit:GetAbsOrigin()
    remove = math.abs(p.x - p.y) > MID_LANE_HALF_WIDTH
  elseif self.config.remove_neutrals and unit:GetClassname() == "npc_dota_creep_neutral" then
    remove = true
  end
  if self:IsLaneCreep(unit) then
    local q = unit:GetAbsOrigin()
    vgprint("VGDEBUG spawn " .. unit:GetUnitName() .. " " .. num(q.x) .. "," .. num(q.y) .. " removed=" .. tostring(remove))
  end
  if remove then
    unit:SetContextThink("vg_remove", function()
      if not unit:IsNull() then UTIL_Remove(unit) end
      return nil
    end, 0.03)
  end
end

function VidyaGym:Event(kind, payload)
  self.event_seq = self.event_seq + 1
  table.insert(self.events, {seq = self.event_seq, kind = kind, t = GameRules:GetGameTime(), payload = payload or ""})
end

function VidyaGym:OnKilled(keys)
  if not self.started then return end
  local killed = EntIndexToHScript(keys.entindex_killed)
  local attacker = keys.entindex_attacker and EntIndexToHScript(keys.entindex_attacker) or nil
  local hero = self:Hero()
  if killed == nil or hero == nil then return end
  local name = killed:GetUnitName()
  if killed == hero then
    self:Event("death", name)
  elseif killed:IsRealHero() and killed:GetTeamNumber() == ENEMY_TEAM then
    self:Event(attacker == hero and "kill" or "enemy_hero_died", name)
  elseif killed:IsTower() then
    self:Event(killed:GetTeamNumber() == TEAM and "tower_lost" or "tower_destroyed", killed:GetName())
  elseif attacker == hero and killed:IsCreep() then
    self:Event(killed:GetTeamNumber() == TEAM and "deny" or "last_hit", name)
  end
end

function VidyaGym:StartMatch()
  local cfg = self.config
  local hero, enemy = self:Hero(), self:EnemyHero()
  if hero == nil or enemy == nil then return false end
  self.started = true
  local function place(unit, xy)
    FindClearSpaceForUnit(unit, Vector(tonumber(xy[1]), tonumber(xy[2]), 0), true)
    unit:Stop()
  end
  place(hero, cfg.spawn)
  place(enemy, cfg.enemy_spawn)
  for _, item in ipairs(cfg.items) do
    if item ~= "none" then hero:AddItemByName(item) end
  end
  hero:SetIdleAcquire(cfg.auto_attack)
  PlayerResource:SetCameraTarget(0, hero)
  self.events = {}
  self.event_seq = 0
  self.seq = -1
  self:LevelAbilities(hero)
  local p, e = hero:GetAbsOrigin(), enemy:GetAbsOrigin()
  vgprint("VGSTARTED " .. cfg.tag .. " hero=" .. hero:GetUnitName() .. " enemy=" .. enemy:GetUnitName()
    .. " spawn=" .. num(p.x) .. "," .. num(p.y) .. " enemy_spawn=" .. num(e.x) .. "," .. num(e.y)
    .. " items=" .. table.concat(cfg.items, ",") .. " difficulty=" .. cfg.difficulty)
  for _, n in ipairs({"dota_goodguys_tower1_mid", "dota_badguys_tower1_mid", "dota_goodguys_tower2_mid", "dota_badguys_tower2_mid"}) do
    local t = Entities:FindByName(nil, n)
    if t then local q = t:GetAbsOrigin() vgprint("VGDEBUG tower " .. n .. " " .. num(q.x) .. "," .. num(q.y)) end
  end
  return true
end

function VidyaGym:LevelAbilities(hero)
  local build = self.config.build
  while hero:GetAbilityPoints() > 0 and self.build_index <= #build do
    local ability = hero:FindAbilityByName(build[self.build_index])
    if ability == nil or ability:GetLevel() >= ability:GetMaxLevel()
        or hero:GetLevel() < ability:GetHeroLevelRequiredToUpgrade() then
      break
    end
    hero:UpgradeAbility(ability)
    self.build_index = self.build_index + 1
  end
end

function VidyaGym:OnThink()
  local ok, err = pcall(function() self:Tick() end)
  if not ok then vgprint("VGERROR think " .. tostring(err)) end
  return 0.1
end

function VidyaGym:Tick()
  if self.config == nil then return end
  local state = GameRules:State_Get()
  if not self.started and state >= DOTA_GAMERULES_STATE_PRE_GAME then
    self:StartMatch()
  end
  local hero = self:Hero()
  if self.started and hero ~= nil then
    self:LevelAbilities(hero)
  elseif not self.started then
    local now = GameRules:GetGameTime()
    if (self.last_wait or 0) + 5 < now then
      self.last_wait = now
      self:PrintStatus()
    end
  end
end

function VidyaGym:OnAct(seq, order)
  local hero = self:Hero()
  if seq == nil or order == nil then return end
  self.seq = seq
  if hero == nil or not self.started or not hero:IsAlive() or order == 0 then return end
  local idx = hero:entindex()
  if order == ORDER_STOP then
    ExecuteOrderFromTable({UnitIndex = idx, OrderType = DOTA_UNIT_ORDER_STOP})
  elseif order >= ORDER_MOVE0 and order < ORDER_ATTACK0 then
    local d = DIRS[order - ORDER_MOVE0 + 1]
    local p = hero:GetAbsOrigin()
    ExecuteOrderFromTable({UnitIndex = idx, OrderType = DOTA_UNIT_ORDER_MOVE_TO_POSITION,
                           Position = Vector(p.x + d[1] * MOVE_STEP, p.y + d[2] * MOVE_STEP, p.z)})
  elseif order >= ORDER_ATTACK0 and order < ORDER_CAST0 then
    local target = self.slots[order - ORDER_ATTACK0 + 1]
    target = target and EntIndexToHScript(target) or nil
    if target ~= nil and not target:IsNull() and target:IsAlive() and hero:GetAttackTarget() ~= target then
      ExecuteOrderFromTable({UnitIndex = idx, OrderType = DOTA_UNIT_ORDER_ATTACK_TARGET, TargetIndex = target:entindex()})
    end
  elseif order >= ORDER_CAST0 and order < ORDER_CAST0 + 4 then
    local ability = hero:FindAbilityByName(self.config.abilities[order - ORDER_CAST0 + 1] or "")
    if ability ~= nil and ability:IsFullyCastable() and hero:GetCurrentActiveAbility() ~= ability then
      ExecuteOrderFromTable({UnitIndex = idx, OrderType = DOTA_UNIT_ORDER_CAST_NO_TARGET, AbilityIndex = ability:entindex()})
    end
  end
end

local function unit_type(unit)
  if unit:IsHero() then return 4 end
  if unit:IsTower() then return 5 end
  if unit:IsBuilding() then return 6 end
  local name = unit:GetUnitName()
  if string.find(name, "siege") then return 3 end
  if string.find(name, "ranged") then return 2 end
  if unit:IsCreep() then return 1 end
  return 7
end

local function tower(name)
  local t = Entities:FindByName(nil, name)
  if t == nil or t:IsNull() or not t:IsAlive() then return {0, 1} end
  return {t:GetHealth(), t:GetMaxHealth()}
end

function VidyaGym:OnObserve(req)
  req = req or "0"
  local hero, enemy = self:Hero(), self:EnemyHero()
  local parts = {"seq=" .. num(self.seq), "t=" .. num(GameRules:GetDOTATime(false, false)),
                 "phase=" .. num(GameRules:State_Get()), "started=" .. num(self.started)}
  self.slots = {}
  if hero ~= nil then
    local p = hero:GetAbsOrigin()
    local f = hero:GetForwardVector()
    local cds, lvls = {}, {}
    for i = 1, 4 do
      local ab = hero:FindAbilityByName(self.config and self.config.abilities[i] or "")
      cds[i] = ab and ab:GetCooldownTimeRemaining() or 0
      lvls[i] = ab and ab:GetLevel() or 0
    end
    local souls = hero:GetModifierStackCount("modifier_nevermore_necromastery", hero) or 0
    local pid = 0
    table.insert(parts, "hero=" .. row({hero:IsAlive(), p.x, p.y, math.deg(math.atan2(f.y, f.x)),
      hero:GetHealth(), hero:GetMaxHealth(), hero:GetMana(), hero:GetMaxMana(), hero:GetLevel(),
      PlayerResource:GetGold(pid), PlayerResource:GetLastHits(pid), PlayerResource:GetDenies(pid),
      PlayerResource:GetKills(pid), PlayerResource:GetDeaths(pid), hero:IsAlive() and 0 or hero:GetTimeUntilRespawn(),
      souls, hero:GetAttackDamage(), hero:GetIdealSpeed()}))
    table.insert(parts, "abilities=" .. row({lvls[1], lvls[2], lvls[3], lvls[4], cds[1], cds[2], cds[3], cds[4]}))
    if enemy ~= nil then
      local seen = enemy:IsAlive() and hero:CanEntityBeSeenByMyTeam(enemy)
      local e = enemy:GetAbsOrigin()
      local epid = enemy:GetPlayerID()
      if seen then
        table.insert(parts, "enemy=" .. row({1, 1, e.x, e.y, enemy:GetHealth(), enemy:GetMaxHealth(),
          enemy:GetMana(), enemy:GetMaxMana(), enemy:GetLevel(), PlayerResource:GetKills(epid),
          PlayerResource:GetDeaths(epid), PlayerResource:GetLastHits(epid), PlayerResource:GetDenies(epid)}))
      else
        table.insert(parts, "enemy=" .. row({0, enemy:IsAlive(), 0, 0, 0, 0, 0, 0, enemy:GetLevel(),
          PlayerResource:GetKills(epid), PlayerResource:GetDeaths(epid), PlayerResource:GetLastHits(epid),
          PlayerResource:GetDenies(epid)}))
      end
    end
    local found = FindUnitsInRadius(TEAM, p, nil, UNIT_RADIUS, DOTA_UNIT_TARGET_TEAM_BOTH,
      DOTA_UNIT_TARGET_HERO + DOTA_UNIT_TARGET_BASIC + DOTA_UNIT_TARGET_BUILDING,
      DOTA_UNIT_TARGET_FLAG_FOW_VISIBLE + DOTA_UNIT_TARGET_FLAG_INVULNERABLE, FIND_CLOSEST, false)
    local rows = {}
    for _, u in ipairs(found) do
      if #rows >= MAX_UNITS then break end
      if u ~= hero and u:IsAlive() and not u:IsCourier() and not u:IsOther() then
        local q = u:GetAbsOrigin()
        local ally = u:GetTeamNumber() == TEAM
        local hp, mhp = u:GetHealth(), u:GetMaxHealth()
        local attackable = not u:IsInvulnerable() and (not ally or (u:IsCreep() and hp < 0.5 * mhp))
        table.insert(rows, row({ally and 1 or 2, unit_type(u), q.x - p.x, q.y - p.y, hp, mhp, attackable}))
        table.insert(self.slots, u:entindex())
      end
    end
    table.insert(parts, "units=" .. table.concat(rows, ";"))
  end
  local own, opp = tower("dota_goodguys_tower1_mid"), tower("dota_badguys_tower1_mid")
  table.insert(parts, "towers=" .. row({own[1], own[2], opp[1], opp[2]}))
  local now = GameRules:GetGameTime()
  local evs = {}
  for _, ev in ipairs(self.events) do
    table.insert(evs, ev.seq .. ":" .. ev.kind .. ":" .. num((now - ev.t) * 1000) .. ":" .. ev.payload)
  end
  self.events = {}
  table.insert(parts, "events=" .. table.concat(evs, ";"))
  local body = table.concat(parts, "|")
  local n = math.ceil(#body / CHUNK)
  for i = 1, n do
    vgprint("VGS " .. req .. " " .. i .. "/" .. n .. " " .. string.sub(body, (i - 1) * CHUNK + 1, i * CHUNK))
  end
end
