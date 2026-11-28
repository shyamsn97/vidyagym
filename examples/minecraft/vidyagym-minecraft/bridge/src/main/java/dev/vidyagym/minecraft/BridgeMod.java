package dev.vidyagym.minecraft;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.List;
import java.util.Optional;
import java.util.stream.Stream;

import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.fabricmc.fabric.api.client.rendering.v1.WorldRenderEvents;
import net.fabricmc.fabric.api.client.screen.v1.ScreenEvents;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.TitleScreen;
import net.minecraft.core.Holder;
import net.minecraft.core.RegistryAccess;
import net.minecraft.core.registries.Registries;
import net.minecraft.world.Difficulty;
import net.minecraft.world.level.GameRules;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.LevelSettings;
import net.minecraft.world.level.WorldDataConfiguration;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.levelgen.FlatLevelSource;
import net.minecraft.world.level.levelgen.WorldDimensions;
import net.minecraft.world.level.levelgen.WorldOptions;
import net.minecraft.world.level.levelgen.flat.FlatLayerInfo;
import net.minecraft.world.level.levelgen.flat.FlatLevelGeneratorSettings;
import net.minecraft.world.level.levelgen.presets.WorldPresets;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Client entrypoint. Creates a throwaway empty (all-air) world at the title screen, and once the
 * player is in it starts the bridge server. The world holds nothing until a reset builds the
 * course it is sent.
 */
public final class BridgeMod implements ClientModInitializer {
	public static final Logger LOG = LoggerFactory.getLogger("vidyagym");
	static final String WORLD = "vidyagym-parkour";

	private static boolean worldRequested = false;
	private static BridgeServer server;

	@Override
	public void onInitializeClient() {
		Bridge bridge = new Bridge();
		ClientTickEvents.START_CLIENT_TICK.register(bridge::startTick);
		ClientTickEvents.END_CLIENT_TICK.register(bridge::endTick);
		WorldRenderEvents.START.register(context -> bridge.frameStart());
		WorldRenderEvents.END.register(context -> bridge.frameRendered());
		ScreenEvents.AFTER_INIT.register((client, screen, w, h) -> {
			if (screen instanceof TitleScreen && !worldRequested) {
				worldRequested = true;
				client.execute(() -> createWorld(client));
			}
		});
		ClientPlayConnectionEvents.JOIN.register((handler, sender, client) -> {
			if (server == null) {
				client.options.pauseOnLostFocus = false;
				server = new BridgeServer(port(), bridge);
				server.start();
			}
		});
	}

	static int port() {
		String env = System.getenv("VIDYAGYM_BRIDGE_PORT");
		if (env == null || env.isBlank()) {
			env = System.getProperty("vidyagym.port", "7777");
		}
		return Integer.parseInt(env.trim());
	}

	/** A fresh singleplayer world every launch: empty void, peaceful, cheats on. */
	private static void createWorld(Minecraft client) {
		try {
			Path dir = client.gameDirectory.toPath().resolve("saves").resolve(WORLD);
			if (Files.exists(dir)) {
				try (Stream<Path> walk = Files.walk(dir)) {
					for (Path p : walk.sorted(Comparator.reverseOrder()).toList()) {
						Files.delete(p);
					}
				}
			}
		} catch (IOException e) {
			LOG.warn("[vidyagym] could not delete the previous world", e);
		}
		LevelSettings settings = new LevelSettings(WORLD, GameType.ADVENTURE, false, Difficulty.PEACEFUL,
				true, new GameRules(), WorldDataConfiguration.DEFAULT);
		LOG.info("[vidyagym] creating world {}", WORLD);
		client.createWorldOpenFlows().createFreshLevel(WORLD, settings, new WorldOptions(0L, false, false),
				BridgeMod::voidDimensions, new TitleScreen());
	}

	private static WorldDimensions voidDimensions(RegistryAccess registries) {
		Holder<Biome> plains = registries.registryOrThrow(Registries.BIOME).getHolderOrThrow(Biomes.PLAINS);
		FlatLevelGeneratorSettings flat = new FlatLevelGeneratorSettings(Optional.empty(), plains, List.of())
				.withBiomeAndLayers(List.of(new FlatLayerInfo(1, Blocks.AIR)), Optional.empty(), plains);
		return WorldPresets.createNormalWorldDimensions(registries)
				.replaceOverworldGenerator(registries, new FlatLevelSource(flat));
	}
}
