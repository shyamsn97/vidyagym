"""Set what VidyaGym needs in the game's settings.save right before launch (macOS or Linux).

VidyaGym snapshots the game's settings directory before launch and restores it when the game
stops, so the player's own settings come back afterwards. Needed: mod loading consent (else the
game shows a consent popup and quits), windowed mode at the requested size, no intro logo,
muted audio, a 60 fps cap.
"""

import json
import re
import sys
from pathlib import Path

ROOT = (
    Path.home() / "Library/Application Support/SlaytheSpire2"
    if sys.platform == "darwin"
    else Path.home() / ".local/share/SlayTheSpire2"
)


def _discover_steam_ids() -> list[str]:
    vdf = (
        Path.home() / "Library/Application Support/Steam/config/loginusers.vdf"
        if sys.platform == "darwin"
        else Path.home() / ".local/share/Steam/config/loginusers.vdf"
    )
    if not vdf.is_file():
        return []
    return re.findall(r'"(7656\d{13})"', vdf.read_text(encoding="utf-8", errors="ignore"))


def _patch_settings(path: Path, width: int, height: int) -> None:
    data: dict = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
    mods = data.get("mod_settings") or {}
    mods["mods_enabled"] = True
    data["mod_settings"] = mods
    data.update(
        fullscreen=False,
        window_size={"X": width, "Y": height},
        window_position={"X": 40, "Y": 60},
        resize_windows=False,
        seen_ea_disclaimer=True,
        skip_intro_logo=True,
        fps_limit=60,
        limit_fps_in_background=False,
        volume_master=0.0,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[vidyagym] prepared {path}")


def main(width: int, height: int) -> None:
    files = sorted(ROOT.glob("*/*/settings.save"))
    if not files:
        # On a fresh Linux/cloud install, seed settings.save with mods_enabled=true so the
        # first launch doesn't exit at the mod-consent dialog.
        targets = [ROOT / "default" / "1" / "settings.save"]
        for sid in _discover_steam_ids():
            targets.append(ROOT / "steam" / sid / "settings.save")
        for target in targets:
            _patch_settings(target, width, height)
        return
    for path in files:
        _patch_settings(path, width, height)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
