"""Keyboard replacement for the upstream Se2Gamepad (same interface: .commands, .run(), .stop()).

W/S forward/back, A/D sideways, Q/E turn left/right, SPACE stop.
Windows console only (msvcrt). A key press sets that axis to +/-1 and it stays
until SPACE or the opposite key, because a console gives key presses, not releases.
Axis signs follow Se2Gamepad: velocity_x forward +, velocity_y left +, velocity_yaw left +.
"""
import threading

KEYS = {"w": ("velocity_x", 1.0), "s": ("velocity_x", -1.0),
        "a": ("velocity_y", 1.0), "d": ("velocity_y", -1.0),
        "q": ("velocity_yaw", 1.0), "e": ("velocity_yaw", -1.0)}


class KeyboardSe2:
    def __init__(self, **_ignored):
        self.commands = {"velocity_x": 0.0, "velocity_y": 0.0, "velocity_yaw": 0.0, "mode_switch": 0}
        self._stopped = threading.Event()
        self._thread = None

    def run(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stopped.set()

    def press(self, ch):
        ch = ch.lower()
        if ch == " ":
            for k in ("velocity_x", "velocity_y", "velocity_yaw"):
                self.commands[k] = 0.0
        elif ch in KEYS:
            axis, val = KEYS[ch]
            self.commands[axis] = 0.0 if self.commands[axis] == val else val  # tap again to release

    def _loop(self):
        import msvcrt
        import time
        print("Keyboard: W/S fwd/back, A/D left/right, Q/E turn, SPACE stop (tap a key again to release it)")
        while not self._stopped.is_set():
            if msvcrt.kbhit():
                self.press(msvcrt.getwch())
            else:
                time.sleep(0.005)
