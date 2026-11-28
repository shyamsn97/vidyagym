package dev.vidyagym.minecraft;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

/** Newline-delimited JSON over TCP on 127.0.0.1, one client at a time. Never runs game code. */
final class BridgeServer extends Thread {
	private final int port;
	private final Bridge bridge;

	BridgeServer(int port, Bridge bridge) {
		super("vidyagym-bridge");
		setDaemon(true);
		this.port = port;
		this.bridge = bridge;
	}

	@Override
	public void run() {
		serve(port);
	}

	void serve(int port) {
		try (ServerSocket socket = new ServerSocket(port, 1, InetAddress.getLoopbackAddress())) {
			BridgeMod.LOG.info("[vidyagym] bridge listening on 127.0.0.1:{}", port);
			while (true) {
				try (Socket client = socket.accept()) {
					client.setTcpNoDelay(true);
					BufferedReader in = new BufferedReader(new InputStreamReader(client.getInputStream(), StandardCharsets.UTF_8));
					BufferedWriter out = new BufferedWriter(new OutputStreamWriter(client.getOutputStream(), StandardCharsets.UTF_8));
					String line;
					while ((line = in.readLine()) != null) {
						if (line.isBlank()) continue;
						JsonObject reply = dispatch(line);
						out.write(reply.toString());
						out.write('\n');
						out.flush();
					}
				} catch (Exception e) {
					BridgeMod.LOG.warn("[vidyagym] client connection ended: {}", e.toString());
				}
				bridge.release();
			}
		} catch (Exception e) {
			BridgeMod.LOG.error("[vidyagym] bridge server failed on port " + port, e);
		}
	}

	JsonObject dispatch(String line) {
		String cmd = "?";
		try {
			JsonObject request = JsonParser.parseString(line).getAsJsonObject();
			cmd = request.has("cmd") ? request.get("cmd").getAsString() : "";
			return switch (cmd) {
				case "hello" -> bridge.hello();
				case "reset" -> bridge.reset(request);
				case "act" -> bridge.act(request);
				case "observe" -> bridge.observe();
				case "close" -> bridge.close();
				default -> error("unknown cmd: " + cmd);
			};
		} catch (Exception e) {
			BridgeMod.LOG.warn("[vidyagym] {} failed: {}", cmd, e.toString());
			return error(cmd + ": " + e.getMessage());
		}
	}

	static JsonObject error(String message) {
		JsonObject reply = new JsonObject();
		reply.addProperty("error", message);
		return reply;
	}
}
