"""
kavram.core.tts_utils — Cross-Platform Sanitized Text-to-Speech Utility
====================================================================
Provides non-blocking, injection-safe spoken notifications across
Windows (System.Speech), macOS (say), and Linux (spd-say).
"""
from __future__ import annotations

import platform
import subprocess


def _speak_tts(text: str) -> None:
    """
    Platform-independent non-blocking spoken voice notification.
    Sanitizes input against shell/PowerShell injection, strips newlines, and caps length.
    """
    if not text:
        return

    # 1. Clean / normalize: remove newlines and null bytes
    sanitized = str(text).replace("\r", " ").replace("\n", " ").replace("\0", "").strip()

    # 2. Defense in depth: cap maximum length to 200 characters
    sanitized = sanitized[:200]

    try:
        current_os = platform.system()
        if current_os == "Windows":
            # PowerShell single-quoted string escaping: ' -> ''
            ps_safe_text = sanitized.replace("'", "''")
            ps_cmd = f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{ps_safe_text}')"
            subprocess.Popen(
                ["powershell", "-Command", ps_cmd],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif current_os == "Darwin":  # macOS
            subprocess.Popen(
                ["say", sanitized],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif current_os == "Linux":  # Linux
            subprocess.Popen(
                ["spd-say", sanitized],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except Exception:
        pass


speak_tts = _speak_tts
