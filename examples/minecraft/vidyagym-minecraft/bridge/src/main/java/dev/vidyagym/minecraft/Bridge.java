package dev.vidyagym.minecraft;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import net.minecraft.SharedConstants;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.PauseScreen;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.util.Mth;
import net.minecraft.world.effect.MobEffect;
import net.minecraft.world.effect.MobEffectInstance;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.level.GameRules;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.Vec3;

/**
 * The bridge's game logic. Network-thread methods (hello, reset, act, observe, close) only hand
 * work to the client thread and copy out the latest snapshot; client-thread methods (startTick,
 * endTick) apply inputs, run resets and read state. The game is never paused or slowed.
 *
 * Holds no task data: every block, the spawn, and every world/player/client setting arrive in
 * reset options and are built exactly as sent.
 */
final class Bridge {
	static final int PROTOCOL = 3;
	static final String VERSION = "0.1.0";
	static final List<String> KEYS = List.of("forward", "back", "left", "right", "jump", "sprint", "sneak");
	static final List<String> AXES = List.of("yaw", "pitch");
	static final long RESET_WAIT_S = 110;
	/** Client ticks the start state must hold still (and chunk meshes stay built) before reset replies. */
	static final int SETTLE_TICKS = 10;

	record Pending(long seq, Map<String, Double> action) {}

	record Event(long seq, String kind, long tick, JsonObject payload, long atNanos) {}

	record BlockSpec(BlockPos pos, Block block) {}

	record Spec(JsonObject options, List<BlockSpec> blocks, Vec3 spawn, float yaw, float pitch,
			GameType gamemode, float health, int food, Map<Holder<MobEffect>, Integer> effects,
			long time, String weather, boolean fallDamage, int fov, boolean hideHud, int renderDistance) {}

	static final class ResetJob {
		final long seed;
		final Spec spec;
		final CompletableFuture<JsonObject> future = new CompletableFuture<>();
		CompletableFuture<JsonObject> built;
		JsonObject buildResult;
		int settled;
		int ticks;

		ResetJob(long seed, Spec spec) {
			this.seed = seed;
			this.spec = spec;
		}
	}

	private final Minecraft mc = Minecraft.getInstance();

	// Network thread -> client thread.
	private volatile Pending pending;
	private volatile ResetJob requested;
	private volatile boolean releaseRequested;

	// Client thread only.
	private Map<String, Double> held;
	private Long applied;
	private ResetJob active;
	private boolean prevOnGround;
	private boolean prevAlive = true;
	private long tick;
	private long eventSeq;

	// Server thread only: blocks the last reset placed, cleared by the next.
	private final Set<BlockPos> placed = new HashSet<>();

	// Published by the client thread, read by the network thread.
	private volatile int epoch;
	private volatile JsonObject snapshot;
	private final List<Event> events = new ArrayList<>();
	private volatile double frameIntervalMs;
	private volatile long frames;
	private long lastFrameNanos;

	// ---------------------------------------------------------------- network thread

	JsonObject hello() {
		JsonObject caps = new JsonObject();
		caps.addProperty("reset", "construct");
		caps.addProperty("events_lossless", true);
		caps.addProperty("deterministic", false);
		// Same seed and options build the same course and start pose (same fingerprint).
		caps.addProperty("seeded_reset", true);
		caps.addProperty("ready", false);
		caps.addProperty("frame_times", true);
		JsonObject reply = new JsonObject();
		reply.addProperty("protocol", PROTOCOL);
		reply.addProperty("game", "minecraft");
		reply.addProperty("game_version", SharedConstants.getCurrentVersion().getName());
		reply.addProperty("bridge_version", VERSION);
		reply.add("capabilities", caps);
		return reply;
	}

	JsonObject reset(JsonObject request) throws Exception {
		long seed = request.has("seed") && !request.get("seed").isJsonNull() ? request.get("seed").getAsLong() : 0L;
		JsonObject options = request.has("options") && request.get("options").isJsonObject()
				? request.getAsJsonObject("options") : new JsonObject();
		Spec spec = parseSpec(options);
		ResetJob job = new ResetJob(seed, spec);
		pending = null;
		requested = job;
		try {
			return job.future.get(RESET_WAIT_S, TimeUnit.SECONDS);
		} catch (java.util.concurrent.TimeoutException e) {
			job.future.cancel(false);
			throw new IllegalStateException("start state not reached within " + RESET_WAIT_S + " s");
		} catch (java.util.concurrent.ExecutionException e) {
			throw new IllegalStateException(e.getCause().getMessage(), e.getCause());
		}
	}

	JsonObject act(JsonObject request) {
		long seq = request.get("seq").getAsLong();
		JsonObject raw = request.has("action") && request.get("action").isJsonObject()
				? request.getAsJsonObject("action") : new JsonObject();
		Map<String, Double> action = new LinkedHashMap<>();
		for (Map.Entry<String, JsonElement> entry : raw.entrySet()) {
			String key = entry.getKey();
			double value = entry.getValue().getAsDouble();
			if (KEYS.contains(key)) {
				if (value != 0 && value != 1) throw new IllegalArgumentException(key + " must be 0 or 1, got " + value);
			} else if (!AXES.contains(key)) {
				throw new IllegalArgumentException("unknown action key: " + key);
			}
			if (!Double.isFinite(value)) throw new IllegalArgumentException(key + " is not finite");
			action.put(key, value);
		}
		synchronized (this) {
			// A turn the game hasn't applied yet still happens: add it to the next one.
			Pending previous = pending;
			if (previous != null) {
				for (String axis : AXES) {
					double carried = previous.action().getOrDefault(axis, 0.0);
					if (carried != 0) action.merge(axis, carried, Double::sum);
				}
			}
			pending = new Pending(seq, action);
		}
		JsonObject reply = new JsonObject();
		reply.addProperty("seq", seq);
		return reply;
	}

	JsonObject observe() {
		JsonObject snap = snapshot;
		if (snap == null) throw new IllegalStateException("no episode yet: send reset first");
		JsonObject reply = new JsonObject();
		for (Map.Entry<String, JsonElement> entry : snap.entrySet()) reply.add(entry.getKey(), entry.getValue());
		JsonArray drained = new JsonArray();
		long now = System.nanoTime();
		synchronized (events) {
			for (Event e : events) {
				JsonObject item = new JsonObject();
				item.addProperty("seq", e.seq());
				item.addProperty("kind", e.kind());
				item.addProperty("tick", e.tick());
				item.addProperty("age_ms", (now - e.atNanos()) / 1e6);
				item.add("payload", e.payload());
				drained.add(item);
			}
			events.clear();
		}
		reply.add("events", drained);
		reply.addProperty("frame_interval_ms", frameIntervalMs);
		reply.addProperty("frames", frames);
		reply.add("info", new JsonObject());
		return reply;
	}

	JsonObject close() {
		release();
		JsonObject reply = new JsonObject();
		reply.addProperty("ok", true);
		return reply;
	}

	void release() {
		pending = null;
		releaseRequested = true;
	}

	// ---------------------------------------------------------------- reset options

	private static void allowOnly(JsonObject object, String where, String... keys) {
		Set<String> allowed = Set.of(keys);
		for (String key : object.keySet()) {
			if (!allowed.contains(key)) throw new IllegalArgumentException("unknown option " + where + key);
		}
		for (String key : keys) {
			if (!object.has(key)) throw new IllegalArgumentException("missing option " + where + key);
		}
	}

	private static Block block(String id) {
		ResourceLocation key = ResourceLocation.tryParse(id);
		if (key == null || !BuiltInRegistries.BLOCK.containsKey(key)) throw new IllegalArgumentException("unknown block: " + id);
		return BuiltInRegistries.BLOCK.get(key);
	}

	/** Validates the whole spec before touching the game; anything unknown or missing is an error. */
	static Spec parseSpec(JsonObject options) {
		allowOnly(options, "", "course", "player", "world", "client");
		JsonObject course = options.getAsJsonObject("course");
		allowOnly(course, "course.", "blocks", "spawn", "yaw", "pitch");
		List<BlockSpec> blocks = new ArrayList<>();
		Set<BlockPos> seen = new HashSet<>();
		for (JsonElement element : course.getAsJsonArray("blocks")) {
			JsonArray b = element.getAsJsonArray();
			if (b.size() != 4) throw new IllegalArgumentException("course.blocks entries are [x, y, z, block_id]");
			BlockPos pos = new BlockPos(b.get(0).getAsInt(), b.get(1).getAsInt(), b.get(2).getAsInt());
			if (!seen.add(pos)) throw new IllegalArgumentException("course.blocks repeats " + pos.toShortString());
			if (pos.getY() < -64 || pos.getY() > 319) throw new IllegalArgumentException("block y out of world: " + pos.getY());
			blocks.add(new BlockSpec(pos, block(b.get(3).getAsString())));
		}
		JsonArray spawn = course.getAsJsonArray("spawn");
		Vec3 spawnPos = new Vec3(spawn.get(0).getAsDouble(), spawn.get(1).getAsDouble(), spawn.get(2).getAsDouble());

		JsonObject player = options.getAsJsonObject("player");
		allowOnly(player, "player.", "gamemode", "health", "food", "effects");
		GameType gamemode = GameType.byName(player.get("gamemode").getAsString(), null);
		if (gamemode == null) throw new IllegalArgumentException("unknown gamemode: " + player.get("gamemode").getAsString());
		Map<Holder<MobEffect>, Integer> effects = new LinkedHashMap<>();
		for (Map.Entry<String, JsonElement> entry : player.getAsJsonObject("effects").entrySet()) {
			ResourceLocation key = ResourceLocation.tryParse(entry.getKey());
			Holder<MobEffect> effect = key == null ? null : BuiltInRegistries.MOB_EFFECT.getHolder(key).orElse(null);
			if (effect == null) throw new IllegalArgumentException("unknown effect: " + entry.getKey());
			int amplifier = entry.getValue().getAsInt();
			if (amplifier < 0 || amplifier > 255) throw new IllegalArgumentException("effect amplifier out of range: " + amplifier);
			effects.put(effect, amplifier);
		}

		JsonObject world = options.getAsJsonObject("world");
		allowOnly(world, "world.", "time", "weather", "fall_damage");
		String weather = world.get("weather").getAsString();
		if (!Set.of("clear", "rain", "thunder").contains(weather)) throw new IllegalArgumentException("unknown weather: " + weather);

		JsonObject client = options.getAsJsonObject("client");
		allowOnly(client, "client.", "fov", "hide_hud", "render_distance");
		int fov = client.get("fov").getAsInt();
		if (fov < 30 || fov > 110) throw new IllegalArgumentException("fov must be 30..110");
		int renderDistance = client.get("render_distance").getAsInt();
		if (renderDistance < 2 || renderDistance > 32) throw new IllegalArgumentException("render_distance must be 2..32");

		return new Spec(options, blocks, spawnPos, course.get("yaw").getAsFloat(), course.get("pitch").getAsFloat(),
				gamemode, player.get("health").getAsFloat(), player.get("food").getAsInt(), effects,
				world.get("time").getAsLong(), weather, world.get("fall_damage").getAsBoolean(),
				fov, client.get("hide_hud").getAsBoolean(), renderDistance);
	}

	// ---------------------------------------------------------------- client thread

	void frameRendered() {
		long now = System.nanoTime();
		if (lastFrameNanos != 0) {
			double dt = (now - lastFrameNanos) / 1e6;
			frameIntervalMs = frameIntervalMs == 0 ? dt : 0.9 * frameIntervalMs + 0.1 * dt;
		}
		lastFrameNanos = now;
		frames++;
	}

	/**
	 * Every rendered frame (before the world is drawn): take up a newly arrived action at once,
	 * the way the game polls real input each frame, so it is applied within one frame rather than
	 * at the next 20 Hz tick. The camera turns now; held keys move the player from the next tick.
	 */
	void frameStart() {
		if (active != null || snapshot == null || pending == null) return;
		applyPending();
		hold();
		LocalPlayer player = mc.player;
		if (player != null) publish(readState(player));
	}

	void startTick(Minecraft client) {
		if (releaseRequested) {
			releaseRequested = false;
			held = null;
		}
		ResetJob job = requested;
		if (job != null && job != active) {
			requested = null;
			if (active != null && !active.future.isDone()) active.future.cancel(false);
			active = job;
			held = null;
			applyClientSettings(job.spec);
		}
		if (active != null) {
			hold();
			stepReset(active);
			return;
		}
		applyPending();
		hold();
	}

	void endTick(Minecraft client) {
		tick++;
		if (active != null) return;
		snapshotState();
	}

	private void applyPending() {
		Pending p;
		synchronized (this) {
			p = pending;
			pending = null;
		}
		if (p == null) return;
		held = p.action();
		applied = p.seq();
		LocalPlayer player = mc.player;
		if (player != null) {
			double yaw = held.getOrDefault("yaw", 0.0);
			double pitch = held.getOrDefault("pitch", 0.0);
			if (yaw != 0 || pitch != 0) {
				player.setYRot(player.getYRot() + (float) yaw);
				player.setXRot(Mth.clamp(player.getXRot() + (float) pitch, -90f, 90f));
			}
		}
	}

	/** Presses the held keys this tick (all released when nothing is held). Camera turns happen once per act. */
	private void hold() {
		var o = mc.options;
		o.keyUp.setDown(down("forward"));
		o.keyDown.setDown(down("back"));
		o.keyLeft.setDown(down("left"));
		o.keyRight.setDown(down("right"));
		o.keyJump.setDown(down("jump"));
		o.keySprint.setDown(down("sprint"));
		o.keyShift.setDown(down("sneak"));
		if (mc.screen instanceof PauseScreen) mc.setScreen(null);
	}

	private boolean down(String key) {
		return held != null && held.getOrDefault(key, 0.0) > 0.5;
	}

	private void applyClientSettings(Spec spec) {
		var o = mc.options;
		o.pauseOnLostFocus = false;
		o.hideGui = spec.hideHud();
		if (o.fov().get() != spec.fov()) o.fov().set(spec.fov());
		if (o.renderDistance().get() != spec.renderDistance()) o.renderDistance().set(spec.renderDistance());
	}

	private void stepReset(ResetJob job) {
		if (job.future.isDone()) {
			active = null;
			return;
		}
		job.ticks++;
		MinecraftServer server = mc.getSingleplayerServer();
		LocalPlayer player = mc.player;
		if (server == null || player == null || mc.level == null) return;
		if (player.isDeadOrDying() || !player.isAlive()) {
			if (job.ticks % 20 == 1) player.respawn();
			return;
		}
		if (mc.screen != null) mc.setScreen(null);
		if (job.built == null) {
			job.built = new CompletableFuture<>();
			CompletableFuture<JsonObject> built = job.built;
			server.execute(() -> {
				try {
					built.complete(build(server, job.spec));
				} catch (Throwable t) {
					built.completeExceptionally(t);
				}
			});
			return;
		}
		if (!job.built.isDone()) return;
		if (job.buildResult == null) {
			try {
				job.buildResult = job.built.join();
			} catch (Exception e) {
				fail(job, "build failed: " + e.getMessage());
				return;
			}
		}
		if (settledAtStart(job, player)) job.settled++;
		else job.settled = 0;
		if (job.settled >= SETTLE_TICKS) {
			try {
				job.future.complete(started(job));
			} catch (Exception e) {
				fail(job, "start failed: " + e);
			}
			active = null;
		}
	}

	private void fail(ResetJob job, String message) {
		BridgeMod.LOG.warn("[vidyagym] reset {}", message);
		job.future.completeExceptionally(new IllegalStateException(message));
		active = null;
	}

	/** The client sees every course block, the player stands still at the spawn, and the chunks are drawn. */
	private boolean settledAtStart(ResetJob job, LocalPlayer player) {
		Spec spec = job.spec;
		for (BlockSpec b : spec.blocks()) {
			if (mc.level.getBlockState(b.pos()).getBlock() != b.block()) return false;
		}
		for (JsonElement cleared : job.buildResult.getAsJsonArray("cleared")) {
			JsonArray p = cleared.getAsJsonArray();
			if (!mc.level.getBlockState(new BlockPos(p.get(0).getAsInt(), p.get(1).getAsInt(), p.get(2).getAsInt())).isAir()) return false;
		}
		Vec3 v = player.getDeltaMovement();
		return Math.abs(player.getX() - spec.spawn().x) < 0.01
				&& Math.abs(player.getZ() - spec.spawn().z) < 0.01
				&& player.onGround()
				&& Math.abs(v.x) < 1e-3 && Math.abs(v.z) < 1e-3
				&& mc.levelRenderer.hasRenderedAllSections();
	}

	private JsonObject started(ResetJob job) throws Exception {
		LocalPlayer player = mc.player;
		epoch++;
		eventSeq = 0;
		synchronized (events) {
			events.clear();
		}
		synchronized (this) {
			pending = null;
		}
		held = null;
		applied = null;
		prevOnGround = player.onGround();
		prevAlive = player.isAlive();
		JsonObject state = readState(player);
		publish(state);

		JsonObject built = job.spec.options().deepCopy();
		built.getAsJsonObject("course").add("blocks", job.buildResult.getAsJsonArray("blocks"));
		JsonArray spawn = new JsonArray();
		spawn.add(job.spec.spawn().x);
		spawn.add(job.spec.spawn().y);
		spawn.add(job.spec.spawn().z);
		built.getAsJsonObject("course").add("spawn", spawn);

		String start = String.format(java.util.Locale.ROOT, "%.2f,%.2f,%.2f,%.1f,%.1f",
				player.getX(), player.getY(), player.getZ(), Mth.wrapDegrees(player.getYRot()), player.getXRot());
		MessageDigest sha = MessageDigest.getInstance("SHA-256");
		sha.update(built.toString().getBytes(StandardCharsets.UTF_8));
		sha.update(start.getBytes(StandardCharsets.UTF_8));
		StringBuilder fingerprint = new StringBuilder();
		for (byte b : sha.digest()) fingerprint.append(String.format("%02x", b));

		JsonObject info = new JsonObject();
		info.add("built", built);
		info.addProperty("seed", job.seed);
		JsonObject reply = new JsonObject();
		reply.addProperty("epoch", epoch);
		reply.addProperty("tick", tick);
		reply.addProperty("fingerprint", fingerprint.substring(0, 16));
		reply.add("state", state);
		reply.add("info", info);
		BridgeMod.LOG.info("[vidyagym] reset epoch {} built {} blocks after {} ticks", epoch, job.spec.blocks().size(), job.ticks);
		return reply;
	}

	private void snapshotState() {
		LocalPlayer player = mc.player;
		if (player == null || snapshot == null) return;
		boolean onGround = player.onGround();
		boolean alive = player.isAlive() && !player.isDeadOrDying();
		if (onGround && !prevOnGround) {
			BlockPos below = player.getOnPos();
			JsonObject payload = new JsonObject();
			payload.addProperty("x", below.getX());
			payload.addProperty("y", below.getY());
			payload.addProperty("z", below.getZ());
			payload.addProperty("block", BuiltInRegistries.BLOCK.getKey(mc.level.getBlockState(below).getBlock()).toString());
			event("landed", payload);
		} else if (!onGround && prevOnGround && player.getDeltaMovement().y > 0) {
			event("jumped", new JsonObject());
		}
		if (!alive && prevAlive) event("died", new JsonObject());
		prevOnGround = onGround;
		prevAlive = alive;
		publish(readState(player));
	}

	private void event(String kind, JsonObject payload) {
		synchronized (events) {
			events.add(new Event(eventSeq++, kind, tick, payload, System.nanoTime()));
		}
	}

	private void publish(JsonObject state) {
		JsonObject snap = new JsonObject();
		snap.addProperty("epoch", epoch);
		if (applied == null) snap.add("seq", JsonNull.INSTANCE);
		else snap.addProperty("seq", applied);
		snap.addProperty("tick", tick);
		snap.add("state", state);
		snapshot = snap;
	}

	private static JsonObject readState(LocalPlayer player) {
		Vec3 v = player.getDeltaMovement();
		JsonObject state = new JsonObject();
		state.addProperty("x", player.getX());
		state.addProperty("y", player.getY());
		state.addProperty("z", player.getZ());
		// Blocks per second (Minecraft moves entities once per 1/20 s tick).
		state.addProperty("vx", v.x * 20);
		state.addProperty("vy", v.y * 20);
		state.addProperty("vz", v.z * 20);
		state.addProperty("yaw", Mth.wrapDegrees(player.getYRot()));
		state.addProperty("pitch", player.getXRot());
		state.addProperty("on_ground", player.onGround() ? 1 : 0);
		state.addProperty("sprinting", player.isSprinting() ? 1 : 0);
		state.addProperty("health", Math.max(0f, player.getHealth()));
		return state;
	}

	// ---------------------------------------------------------------- server thread

	/** Clears the previous course, builds this one and puts the player at the spawn, as sent. */
	private JsonObject build(MinecraftServer server, Spec spec) {
		ServerLevel level = server.overworld();
		ServerPlayer player = server.getPlayerList().getPlayers().get(0);
		GameRules rules = server.getGameRules();
		rules.getRule(GameRules.RULE_DAYLIGHT).set(false, server);
		rules.getRule(GameRules.RULE_WEATHER_CYCLE).set(false, server);
		rules.getRule(GameRules.RULE_DOMOBSPAWNING).set(false, server);
		rules.getRule(GameRules.RULE_DO_IMMEDIATE_RESPAWN).set(true, server);
		rules.getRule(GameRules.RULE_ANNOUNCE_ADVANCEMENTS).set(false, server);
		rules.getRule(GameRules.RULE_FALL_DAMAGE).set(spec.fallDamage(), server);

		Set<BlockPos> next = new HashSet<>();
		for (BlockSpec b : spec.blocks()) next.add(b.pos());
		JsonArray cleared = new JsonArray();
		BlockState air = Blocks.AIR.defaultBlockState();
		for (BlockPos pos : placed) {
			if (!next.contains(pos)) {
				level.setBlock(pos, air, Block.UPDATE_CLIENTS);
				JsonArray p = new JsonArray();
				p.add(pos.getX());
				p.add(pos.getY());
				p.add(pos.getZ());
				cleared.add(p);
			}
		}
		placed.clear();
		for (BlockSpec b : spec.blocks()) {
			level.setBlock(b.pos(), b.block().defaultBlockState(), Block.UPDATE_CLIENTS);
			placed.add(b.pos());
		}
		for (Entity entity : level.getAllEntities()) {
			if (!(entity instanceof ServerPlayer)) entity.discard();
		}

		level.setDayTime(spec.time());
		switch (spec.weather()) {
			case "rain" -> level.setWeatherParameters(0, 1_000_000, true, false);
			case "thunder" -> level.setWeatherParameters(0, 1_000_000, true, true);
			default -> level.setWeatherParameters(1_000_000, 0, false, false);
		}
		level.setDefaultSpawnPos(BlockPos.containing(spec.spawn()), spec.yaw());

		player.setGameMode(spec.gamemode());
		player.removeAllEffects();
		for (Map.Entry<Holder<MobEffect>, Integer> e : spec.effects().entrySet()) {
			player.addEffect(new MobEffectInstance(e.getKey(), MobEffectInstance.INFINITE_DURATION, e.getValue(), false, false, false));
		}
		player.getInventory().clearContent();
		player.setHealth(Math.min(spec.health(), player.getMaxHealth()));
		player.getFoodData().setFoodLevel(spec.food());
		player.getFoodData().setSaturation(5f);
		player.setSprinting(false);
		player.setDeltaMovement(Vec3.ZERO);
		player.resetFallDistance();
		player.teleportTo(level, spec.spawn().x, spec.spawn().y, spec.spawn().z, spec.yaw(), spec.pitch());
		player.setDeltaMovement(Vec3.ZERO);

		// Read the world back, so info.built reports what is really there.
		JsonArray blocks = new JsonArray();
		for (BlockSpec b : spec.blocks()) {
			JsonArray item = new JsonArray();
			item.add(b.pos().getX());
			item.add(b.pos().getY());
			item.add(b.pos().getZ());
			item.add(BuiltInRegistries.BLOCK.getKey(level.getBlockState(b.pos()).getBlock()).toString());
			blocks.add(item);
		}
		JsonObject result = new JsonObject();
		result.add("blocks", blocks);
		result.add("cleared", cleared);
		return result;
	}
}
