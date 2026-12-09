"""Create a desktop shortcut that starts NeuroPyGuiN from this checkout (Windows).

Run it with the Python environment the app should use (or press Run in an IDE):

    python tools/make_shortcut.py

The shortcut starts ``main.py`` with that environment's ``pythonw.exe`` (no
console window), uses this folder as working directory and shows the penguin
icon. Running it again simply replaces the shortcut. The installer
(``Install-NeuroPyGuiN.bat``) makes its own shortcuts for a managed install;
this script is for people who run the app from a development checkout.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Parameters (edit here)
# ---------------------------------------------------------------------------

#: Name of the shortcut file on the desktop (without ".lnk").
SHORTCUT_NAME = "NeuroPyGuiN"

#: Text shown when the mouse rests on the shortcut.
DESCRIPTION = "Neural recording analysis"

ROOT = Path(__file__).resolve().parents[1]
ENTRY_SCRIPT = ROOT / "main.py"
ICON = ROOT / "neuropyguin" / "assets" / "neuropyguin.ico"


def windowless_python() -> Path:
    """The interpreter that runs without a console window, next to this one."""
    candidate = Path(sys.executable).with_name("pythonw.exe")
    return candidate if candidate.is_file() else Path(sys.executable)


def shortcut_details() -> dict:
    """Everything the shortcut holds, as plain text."""
    return {
        "name": SHORTCUT_NAME,
        "target": str(windowless_python()),
        "arguments": subprocess.list2cmdline([str(ENTRY_SCRIPT)]),
        "folder": str(ROOT),
        "icon": str(ICON),
        "description": DESCRIPTION,
    }


def create_shortcut() -> Path:
    """Write the shortcut to the user's desktop and return its path."""
    if not sys.platform.startswith("win"):
        raise SystemExit("This script makes a Windows shortcut. On Linux use Install-NeuroPyGuiN.sh.")
    if not ICON.is_file():
        raise SystemExit(f"Missing icon: {ICON}")
    # The details travel as base64 JSON so spaces, quotes and accents in paths survive.
    data = base64.b64encode(json.dumps(shortcut_details()).encode("utf-8")).decode("ascii")
    script = """
$ErrorActionPreference = 'Stop'
$d = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('DATA')) | ConvertFrom-Json
$path = Join-Path ([Environment]::GetFolderPath('DesktopDirectory')) ($d.name + '.lnk')
$link = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
$link.TargetPath = $d.target
$link.Arguments = $d.arguments
$link.WorkingDirectory = $d.folder
$link.IconLocation = $d.icon
$link.Description = $d.description
$link.Save()
Write-Output $path
""".replace("DATA", data)
    # The script goes through a temporary file: some security software stops
    # PowerShell when the same script is passed as one encoded command.
    handle, script_path = tempfile.mkstemp(suffix=".ps1")
    try:
        with os.fdopen(handle, "w", encoding="utf-8-sig") as script_file:
            script_file.write(script)
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script_path],
            capture_output=True, text=True, check=False,
        )
    finally:
        os.remove(script_path)
    if result.returncode != 0:
        raise SystemExit(f"Could not create the shortcut:\n{result.stderr.strip()}")
    return Path(result.stdout.strip().splitlines()[-1])


def main() -> None:
    path = create_shortcut()
    print(f"Created {path}")
    print(f"  starts: {windowless_python()} {ENTRY_SCRIPT}")


if __name__ == "__main__":
    main()
