"""Domain errors. Every error carries an actionable hint for the user."""

from __future__ import annotations

import platform


class SonarError(Exception):
    """Base error. ``hint`` tells the user how to fix the problem."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:
        return self.message if not self.hint else f"{self.message}\n→ {self.hint}"


class ConfigError(SonarError):
    """Invalid or unsafe configuration."""


class DeviceNotFoundError(SonarError):
    """The requested audio device does not exist or lacks the needed channels."""


class UnsupportedSampleRateError(SonarError):
    """The device does not support the requested sample rate."""


class MicrophonePermissionError(SonarError):
    """The OS blocked microphone access (usually shows up as digital silence)."""


class ClippingError(SonarError):
    """The recording saturated the ADC, which distorts the matched filter."""


class LowSNRError(SonarError):
    """The emitted chirp could not be told apart from the background noise."""


class BandOutOfResponseError(SonarError):
    """The configured band is outside what the speaker/microphone can reproduce."""


class AudioIOError(SonarError):
    """Any other audio backend failure."""


class IncompatibleBackgroundError(SonarError):
    """A stored background profile does not match the current configuration."""


def microphone_permission_hint(system: str | None = None) -> str:
    """OS-specific instructions to grant microphone access to the terminal."""
    system = system or platform.system()
    if system == "Windows":
        return (
            "Windows: Settings → Privacy & security → Microphone. Turn on "
            "'Microphone access' and 'Let desktop apps access your microphone'. "
            "Also check that the microphone is not muted under "
            "Settings → System → Sound → Input."
        )
    if system == "Darwin":
        return (
            "macOS: System Settings → Privacy & Security → Microphone. Enable your "
            "terminal (Terminal, iTerm, VS Code...), then restart it. If it is absent "
            "from the list, run `tccutil reset Microphone` and try again."
        )
    if system == "Linux":
        return (
            "Linux: check that the input source is not muted (`pactl list sources`, "
            "`pavucontrol`), that your user belongs to the `audio` group, and, for "
            "Flatpak/Snap, that the app has microphone permission (`snap connect ...:audio-record`)."
        )
    return "Check the operating system's microphone permissions for this terminal."
