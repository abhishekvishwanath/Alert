"""
Raspberry Pi hardware alarm hook. Safe on non-Pi (no RPi.GPIO): prints only.

Environment:
  ALARM_GPIO_PIN   — BCM pin for buzzer/relay; unset = no GPIO, log only
  ALARM_ACTIVE_HIGH — "1" (default) or "0" for active-low devices
  ALARM_PULSE_MS    — pulse duration in ms (default 200)
"""

from __future__ import annotations

import os
import time
from typing import Callable, Optional

_initialized = False
_pulse: Optional[Callable[[], None]] = None
_cleanup: Optional[Callable[[], None]] = None
_log_only: bool = True


def _init() -> None:
    global _initialized, _pulse, _cleanup, _log_only
    if _initialized:
        return
    _initialized = True

    pin_s = os.environ.get("ALARM_GPIO_PIN", "").strip()
    if not pin_s:
        _log_only = True
        return

    try:
        import RPi.GPIO as GPIO  # type: ignore[import-untyped]
    except ImportError:
        _log_only = True
        return

    _log_only = False
    pin = int(pin_s)
    active_high = os.environ.get("ALARM_ACTIVE_HIGH", "1") not in ("0", "false", "False", "no")
    pulse_ms = int(os.environ.get("ALARM_PULSE_MS", "200"))

    GPIO.setmode(GPIO.BCM)
    GPIO.setup(pin, GPIO.OUT)
    off = GPIO.LOW if active_high else GPIO.HIGH
    on = GPIO.HIGH if active_high else GPIO.LOW
    GPIO.output(pin, off)

    def pulse() -> None:
        GPIO.output(pin, on)
        time.sleep(pulse_ms / 1000.0)
        GPIO.output(pin, off)

    def cleanup() -> None:
        try:
            GPIO.output(pin, off)
        finally:
            GPIO.cleanup()

    _pulse = pulse
    _cleanup = cleanup


def trigger_alarm(reason: str = "") -> None:
    """Pulse GPIO if configured; always print for logging."""
    _init()
    print(f"[ALARM] {reason}", flush=True)
    if not _log_only and _pulse is not None:
        _pulse()


def cleanup_alarm() -> None:
    _init()
    if _cleanup is not None:
        _cleanup()
