"""Set what VidyaGym needs in the game's settings.save right before launch.

VidyaGym snapshots ~/Library/Application Support/SlaytheSpire2 (settings_dirs) before the launch
and restores it when the game stops, so the player's own settings come back afterwards.
Needed: mod loading consent (else the game shows a consent popup and quits), windowed mode at
the requested size, no intro logo, muted audio, a 60 fps cap.
"""

import json
import sys
from pathlib import Path

ROOT = Path.home() / "Library/Application Support/SlaytheSpire2"


def main(width: int, height: int) -> None:
    files = sorted(ROOT.glob("*/*/settings.save"))
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        mods = data.get("mod_settings") or {}
        mods["mods_enabled"] = True
        data["mod_settings"] = mods
        data.update(
            fullscreen=False,
            window_size={"X": width, "Y": height},
            window_position={"X": 40, "Y": 60},
            resize_windows=False,
            skip_intro_logo=True,
            fps_limit=60,
            limit_fps_in_background=False,
            volume_master=0.0,
        )
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"[vidyagym] prepared {path}")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
