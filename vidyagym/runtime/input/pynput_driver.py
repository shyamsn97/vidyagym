"""Cross-platform host keyboard & relative mouse driver backed by `pynput`."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterable
from typing import Any

from vidyagym.gym.input_space import InputConfig
from vidyagym.runtime.input.protocol import InputError, InputStateTracker


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_PRELOAD", None)
    return env


def _focus_window(pids: Iterable[int]) -> None:
    """Best-effort focus of the game's largest visible window."""

    win_id: int | None = None
    try:
        from vidyagym.runtime.capture.core import game_window

        win = game_window(pids)
        if win and win.get("id"):
            win_id = int(win["id"])
    except Exception:
        win_id = None

    if sys.platform.startswith("linux"):
        xdotool = shutil.which("xdotool")
        if win_id is not None and xdotool:
            subprocess.run(
                [xdotool, "windowactivate", "--sync", str(win_id)],
                capture_output=True,
                env=_clean_env(),
                timeout=3,
            )
            return
        if win_id is not None:
            try:
                from Xlib import X, display  # type: ignore[import-untyped]

                dpy = display.Display()
                try:
                    w = dpy.create_resource_object("window", win_id)
                    w.configure(stack_mode=X.Above)
                    dpy.set_input_focus(w, X.RevertToParent, X.CurrentTime)
                    dpy.flush()
                finally:
                    dpy.close()
            except Exception:
                pass
    elif sys.platform == "darwin":
        for pid in pids:
            try:
                subprocess.run(
                    [
                        "osascript",
                        "-e",
                        f'tell application "System Events" to set frontmost of first process '
                        f"whose unix id is {int(pid)} to true",
                    ],
                    capture_output=True,
                    timeout=2,
                )
                return
            except Exception:
                continue
    elif sys.platform == "win32" and win_id is not None:
        try:
            import ctypes

            ctypes.windll.user32.SetForegroundWindow(win_id)
        except Exception:
            pass


def _window_rect(pids: Iterable[int]) -> tuple[float, float, float, float] | None:
    """Return `(x, y, width, height)` of the game's largest visible window, if found."""

    try:
        from vidyagym.runtime.capture.core import game_window

        win = game_window(pids)
        if win and int(win.get("width", 0)) > 0 and int(win.get("height", 0)) > 0:
            return (
                float(win.get("x", 0)),
                float(win.get("y", 0)),
                float(win["width"]),
                float(win["height"]),
            )
    except Exception:
        pass
    return None


def _build_key_map(key_enum: Any) -> dict[str, Any]:
    """Map canonical `STANDARD_KEYBOARD_KEYS` names to `pynput.keyboard.Key` or char."""

    specials = {
        "space": key_enum.space,
        "shift": key_enum.shift_l,
        "ctrl": key_enum.ctrl_l,
        "alt": key_enum.alt_l,
        "tab": key_enum.tab,
        "esc": key_enum.esc,
        "enter": key_enum.enter,
        "up": key_enum.up,
        "down": key_enum.down,
        "left": key_enum.left,
        "right": key_enum.right,
    }
    return specials


class PynputInputDriver:
    """Drives keyboard keys, mouse buttons, and relative mouse look via `pynput`.

    On Linux X11, relative mouse motion uses `Xlib.ext.xtest.fake_input` (already installed as a
    dependency of `pynput`) with `detail=1` so pointer-grabbed FPS games receive true unclamped
    relative deltas instead of screen-edge-clamped cursor positions.
    """

    def __init__(
        self,
        *,
        keyboard: Any = None,
        mouse: Any = None,
        key_enum: Any = None,
        button_enum: Any = None,
    ) -> None:
        injected = keyboard is not None or mouse is not None
        if keyboard is None or mouse is None or key_enum is None or button_enum is None:
            try:
                from pynput.keyboard import Controller as KbController, Key
                from pynput.mouse import Button, Controller as MouseController
            except Exception as exc:
                raise InputError(f"pynput host input backend unavailable: {exc}") from exc
            keyboard = keyboard or KbController()
            mouse = mouse or MouseController()
            key_enum = key_enum or Key
            button_enum = button_enum or Button

        self._kb = keyboard
        self._mouse = mouse
        self._special_keys = _build_key_map(key_enum)
        self._buttons: dict[str, Any] = {
            "mouse_left": button_enum.left,
            "mouse_right": button_enum.right,
            "mouse_middle": button_enum.middle,
        }
        self._tracker = InputStateTracker()
        self._focused_once = injected
        self._use_x11_relative = sys.platform.startswith("linux") and not injected
        self._x11_dpy: Any = None
        if self._use_x11_relative:
            self._init_x11_relative()

    def _init_x11_relative(self) -> None:
        try:
            from Xlib import display  # type: ignore[import-untyped]

            self._x11_dpy = display.Display()
        except Exception:
            self._x11_dpy = None

    def _move_relative(self, dx: int, dy: int) -> None:
        if not dx and not dy:
            return
        if self._use_x11_relative:
            if self._x11_dpy is None:
                self._init_x11_relative()
            if self._x11_dpy is not None:
                try:
                    from Xlib import X  # type: ignore[import-untyped]
                    from Xlib.ext import xtest  # type: ignore[import-untyped]

                    xtest.fake_input(self._x11_dpy, X.MotionNotify, detail=1, x=dx, y=dy)
                    self._x11_dpy.flush()
                    return
                except Exception:
                    pass
        self._mouse.move(dx, dy)

    def _press_or_release(self, name: str, *, is_press: bool) -> None:
        if name in self._buttons:
            btn = self._buttons[name]
            if is_press:
                self._mouse.press(btn)
            else:
                self._mouse.release(btn)
            return
        key = self._special_keys.get(name, name)
        if is_press:
            self._kb.press(key)
        else:
            self._kb.release(key)

    def _move_cursor_normalized(
        self, nx: float, ny: float, *, pids: Iterable[int]
    ) -> None:
        rect = _window_rect(pids)
        if rect is None:
            return
        wx, wy, ww, wh = rect
        abs_x = int(round(wx + nx * ww))
        abs_y = int(round(wy + ny * wh))
        self._mouse.position = (abs_x, abs_y)

    def _scroll(self, dy: int) -> None:
        if not dy:
            return
        scroll_fn = getattr(self._mouse, "scroll", None)
        if callable(scroll_fn):
            scroll_fn(0, dy)

    def focus(self, *, pids: Iterable[int]) -> None:
        _focus_window(pids)
        self._focused_once = True

    def apply(
        self,
        action: dict[str, Any],
        *,
        pids: Iterable[int],
        config: InputConfig,
        focus: bool = False,
    ) -> None:
        if focus or not self._focused_once:
            self.focus(pids=pids)
        cursor_target = self._tracker.compute_cursor_target(action, config)
        if cursor_target is not None:
            self._move_cursor_normalized(cursor_target[0], cursor_target[1], pids=pids)
        pressed, released = self._tracker.diff_keys(
            action, active_controls=config.active_controls or None
        )
        dx, dy = self._tracker.compute_mouse_delta(action, config)
        scroll = self._tracker.compute_scroll(action, config)
        for name in released:
            self._press_or_release(name, is_press=False)
        for name in pressed:
            self._press_or_release(name, is_press=True)
        self._move_relative(dx, dy)
        self._scroll(scroll)
        type_text = action.get("type_text")
        if isinstance(type_text, str) and type_text:
            type_fn = getattr(self._kb, "type", None)
            if callable(type_fn):
                type_fn(type_text)

    def release_all(self) -> None:
        for name in self._tracker.clear_held():
            self._press_or_release(name, is_press=False)

    def close(self) -> None:
        self.release_all()
        if self._x11_dpy is not None:
            try:
                self._x11_dpy.close()
            except Exception:
                pass
            self._x11_dpy = None


__all__ = ["PynputInputDriver"]
