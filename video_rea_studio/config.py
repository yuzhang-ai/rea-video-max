"""Environment and tool discovery for Video-REA-Studio."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Toolchain:
    """Resolved local executables, runtimes, and cache paths."""

    ffmpeg: str
    ffprobe: str
    rea_video_cmd: list[str]
    rea_models_dir: Path
    faster_whisper_python: str | None
    yt_dlp: str | None
    chinese_font: Path | None
    proxy_url: str | None


def _is_ascii_path(path: Path) -> bool:
    try:
        str(path).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def resolve_rea_models_dir(explicit: str | None = None) -> Path:
    """Return an ASCII-safe model cache dir on Windows so OpenCV YuNet/DNN never chokes on Unicode user paths."""
    raw = explicit or os.getenv("REA_VIDEO_MODELS", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()

    default_cache = Path.home() / ".cache" / "rea-video" / "models"
    if os.name == "nt" and not _is_ascii_path(default_cache):
        drive = os.getenv("SystemDrive", "C:")
        ascii_dir = Path(f"{drive}/rea-models")
        ascii_dir.mkdir(parents=True, exist_ok=True)
        # Seed from default cache if models were previously downloaded there.
        if default_cache.is_dir():
            for item in default_cache.iterdir():
                target = ascii_dir / item.name
                if item.is_file() and not target.exists() and not item.name.endswith(".part"):
                    shutil.copy2(item, target)
        return ascii_dir
    default_cache.mkdir(parents=True, exist_ok=True)
    return default_cache


def resolve_rea_video_cmd(explicit: str | None = None) -> list[str]:
    """Locate `rea-video` CLI or `python -m rea_video` command."""
    if explicit:
        return [explicit]
    env_bin = os.getenv("REA_VIDEO_BIN", "").strip()
    if env_bin:
        return [env_bin]
    found = shutil.which("rea-video")
    if found:
        return [found]

    # Check active Python environment and local workspace virtualenv.
    candidates = [
        Path(sys.executable).with_name("rea-video.exe" if os.name == "nt" else "rea-video"),
        Path(__file__).resolve().parent.parent / ".venv" / ("Scripts/rea-video.exe" if os.name == "nt" else "bin/rea-video"),
    ]
    for cand in candidates:
        if cand.is_file():
            return [str(cand)]

    # Fallback to current Python if rea_video is importable there.
    return [sys.executable, "-m", "rea_video"]


def resolve_faster_whisper_python(explicit: str | None = None) -> str | None:
    """Locate a Python interpreter that has `faster_whisper` installed."""
    if explicit and Path(explicit).is_file():
        return explicit
    env_py = os.getenv("FW_PYTHON", "").strip()
    if env_py and Path(env_py).is_file():
        return env_py

    candidates = [
        Path.home() / ".cache" / "video-to-subtitle-summary" / "faster-whisper-venv" / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        ),
        Path(__file__).resolve().parent.parent / ".venv-asr" / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        ),
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)

    try:
        import faster_whisper  # noqa: F401
        return sys.executable
    except ImportError:
        return None


def resolve_chinese_font() -> Path | None:
    """Locate a readable CJK font for storyboard/chart rendering."""
    candidates: list[Path] = []
    if os.name == "nt":
        win_fonts = Path(os.getenv("WINDIR", r"C:\Windows")) / "Fonts"
        candidates.extend([
            win_fonts / "msyh.ttc",
            win_fonts / "msyhbd.ttc",
            win_fonts / "simhei.ttf",
            win_fonts / "Deng.ttf",
            win_fonts / "simsun.ttc",
        ])
    else:
        candidates.extend([
            Path("/System/Library/Fonts/PingFang.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        ])
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def resolve_system_proxy() -> str | None:
    """Return configured HTTP proxy or Windows Internet Settings proxy."""
    for var in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
        val = os.getenv(var, "").strip()
        if val:
            return val
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
            ) as key:
                enabled, _ = winreg.QueryValueEx(key, "ProxyEnable")
                server, _ = winreg.QueryValueEx(key, "ProxyServer")
                if enabled and server:
                    server_str = str(server).strip()
                    if not server_str.startswith(("http://", "https://")):
                        server_str = f"http://{server_str}"
                    return server_str
        except OSError:
            pass
    return None


def resolve_yt_dlp() -> str | None:
    """Prefer yt-dlp installed inside the current virtualenv before falling back to system PATH."""
    exe_name = "yt-dlp.exe" if os.name == "nt" else "yt-dlp"
    venv_cand = Path(sys.executable).with_name(exe_name)
    if venv_cand.is_file():
        return str(venv_cand)
    return shutil.which("yt-dlp")


def discover_toolchain(
    *,
    rea_bin: str | None = None,
    rea_models: str | None = None,
    fw_python: str | None = None,
) -> Toolchain:
    """Discover all runtime binaries and fallback locations."""
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    ffprobe = shutil.which("ffprobe") or "ffprobe"
    return Toolchain(
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        rea_video_cmd=resolve_rea_video_cmd(rea_bin),
        rea_models_dir=resolve_rea_models_dir(rea_models),
        faster_whisper_python=resolve_faster_whisper_python(fw_python),
        yt_dlp=resolve_yt_dlp(),
        chinese_font=resolve_chinese_font(),
        proxy_url=resolve_system_proxy(),
    )
