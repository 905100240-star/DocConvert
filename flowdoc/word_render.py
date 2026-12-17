"""Optional local pagination check for newly generated DOCX on Windows desktops."""

import os
import subprocess
from pathlib import Path

# The file name is always supplied as data. Never insert user paths into code.
_RENDER = r"""
$ErrorActionPreference = 'Stop'
$word = $null
$doc = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $word.AutomationSecurity = 3
    $doc = $word.Documents.Open($env:FLOWDOC_RENDER_INPUT, $false, $true, $false)
    $doc.Repaginate()
    $doc.ExportAsFixedFormat($env:FLOWDOC_RENDER_OUTPUT, 17)
} finally {
    try {
        if ($null -ne $doc) {
            $doc.Close([ref]$false)
            [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($doc)
        }
    } finally {
        if ($null -ne $word) {
            $word.Quit()
            [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($word)
        }
    }
}
"""


def powershell():
    return (
        Path(os.environ.get("SystemRoot", r"C:\Windows"))
        / r"System32\WindowsPowerShell\v1.0\powershell.exe"
    )


def available():
    if os.name != "nt" or not powershell().is_file():
        return False
    import winreg

    try:
        cls = winreg.QueryValue(winreg.HKEY_CLASSES_ROOT, r"Word.Application\CLSID")
        command = winreg.QueryValue(
            winreg.HKEY_CLASSES_ROOT, "CLSID\\" + cls + "\\LocalServer32"
        )
    except OSError:
        return False
    i = command.lower().find("winword.exe")
    return i >= 0 and Path(command[: i + len("winword.exe")].strip(' "')).is_file()


def render_word(path):
    if not available():
        raise FileNotFoundError(
            "未找到 Microsoft Word 桌面版或 Windows PowerShell。可关闭 Word 检查后重试。"
        )
    path = path.resolve()
    dest = path.with_suffix(".pdf")
    try:
        subprocess.run(
            [
                str(powershell()),
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                _RENDER,
            ],
            env={
                **os.environ,
                "FLOWDOC_RENDER_INPUT": str(path),
                "FLOWDOC_RENDER_OUTPUT": str(dest),
            },
            creationflags=subprocess.CREATE_NO_WINDOW,
            capture_output=True,
            check=True,
            timeout=180,
        )
        if not dest.is_file():
            raise OSError("Missing Word output")
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "本机 Word 无法完成分页检查。请确认 Word 能正常打开，或关闭 Word 检查后重试。"
        ) from exc
