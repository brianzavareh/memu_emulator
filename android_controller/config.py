"""
Configuration management for the emulator controller.

Three emulators are supported, picked with the EMULATOR environment variable:
"bluestacks" (default), "ldplayer" or "memu". This module finds each one's executables,
instances and ADB ports.
"""

import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

# GUESS: default BlueStacks 5 locations; also checked via BLUESTACKS_CONF / BLUESTACKS_DIR env vars.
_CONF_CANDIDATES = [
    "C:/ProgramData/BlueStacks_nxt/bluestacks.conf",
    "C:/ProgramData/BlueStacks_msi5/bluestacks.conf",
]
_PLAYER_CANDIDATES = [
    "C:/Program Files/BlueStacks_nxt/HD-Player.exe",
    "C:/Program Files/BlueStacks_msi5/HD-Player.exe",
]
# Lines look like: bst.instance.Pie64_1.status.adb_port="5565"
_CONF_LINE = re.compile(r'^bst\.instance\.([^.]+)\.(display_name|status\.adb_port)="(.*)"\s*$')
_conf_cache: Dict[str, Any] = {}
# GUESS: default LDPlayer 9 install folder; override with LDPLAYER_DIR.
_LDPLAYER_DIRS = ["C:/LDPlayer/LDPlayer9", "D:/LDPlayer/LDPlayer9"]
_ld_cache: List[Any] = [0.0, []]
_MEMU_DIRS = ["C:/Program Files/Microvirt/MEmu", "D:/Program Files/Microvirt/MEmu"]
_memu_cache: List[Any] = [0.0, []]
EMULATORS = ("bluestacks", "ldplayer", "memu")


def emulator_name() -> str:
    """Which emulator to drive: 'bluestacks' (default), 'ldplayer' or 'memu', from the EMULATOR env var."""
    name = os.environ.get("EMULATOR", "bluestacks").strip().lower()
    if name not in EMULATORS:
        raise ValueError(f"EMULATOR must be one of {EMULATORS}, not {name!r}")
    return name


def find_ldplayer_dir() -> Optional[str]:
    """LDPlayer install folder (holds ldconsole.exe and adb.exe), or None."""
    for d in [os.environ.get("LDPLAYER_DIR", "")] + _LDPLAYER_DIRS:
        if d and (Path(d) / "ldconsole.exe").is_file():
            return d
    return None


def parse_ldconsole_list2(text: str) -> List[Dict[str, Any]]:
    """Parse `ldconsole list2` lines: index,title,top_hwnd,render_hwnd,running,pid,vbox_pid,w,h,dpi."""
    instances = []
    for line in text.splitlines():
        f = line.strip().split(",")
        if len(f) >= 5 and f[0].isdigit():
            idx = int(f[0])
            instances.append({"index": idx, "name": f[1], "display_name": f[1],
                              "adb_port": 5555 + 2 * idx, "running": f[4] == "1",
                              "window_class": "RenderWindow"})
    return instances


def read_ldplayer_instances() -> List[Dict[str, Any]]:
    """LDPlayer instances from `ldconsole list2` (cached for 3 s: it is called on every screenshot)."""
    if time.time() - _ld_cache[0] < 3:
        return _ld_cache[1]
    d = find_ldplayer_dir()
    if not d:
        return []
    try:
        out = subprocess.run([str(Path(d) / "ldconsole.exe"), "list2"], capture_output=True,
                             text=True, timeout=10, errors="replace").stdout
    except Exception as e:
        print(f"Error running ldconsole list2: {e}")
        return []
    _ld_cache[:] = [time.time(), parse_ldconsole_list2(out)]
    return _ld_cache[1]


def find_memu_dir() -> Optional[str]:
    """MEmu install folder (holds memuc.exe and adb.exe), or None. MEMU_DIR overrides."""
    dirs = [os.environ.get("MEMU_DIR", "")]
    try:
        import winreg
        for key in (r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\MEmu",
                    r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\MEmu"):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                    dirs.append(str(Path(winreg.QueryValueEx(k, "InstallLocation")[0]) / "MEmu"))
            except OSError:
                pass
    except ImportError:
        pass
    for d in dirs + _MEMU_DIRS:
        if d and (Path(d) / "memuc.exe").is_file():
            return d
    return None


def memuc_env() -> Dict[str, str]:
    """Env for memuc.exe: its manifest asks for admin (WinError 740); RunAsInvoker runs it as the current user."""
    return dict(os.environ, __COMPAT_LAYER="RunAsInvoker")


def parse_memuc_listvms(text: str) -> List[Dict[str, Any]]:
    """Parse `memuc listvms` lines: index,title,top_hwnd,running,pid[,disk]. ADB port is 21503 + 10*index."""
    instances = []
    for line in text.splitlines():
        f = line.strip().split(",")
        if len(f) >= 5 and f[0].isdigit():
            idx = int(f[0])
            # "running" is unreliable when memuc runs unelevated (says 0 for a running VM); use adb instead.
            # MEmu draws Android in a nested "subWin" child (owned by MEmuHeadless.exe).
            instances.append({"index": idx, "name": f[1], "display_name": f[1],
                              "adb_port": 21503 + 10 * idx, "running": f[3] == "1",
                              "window_class": "subWin"})
    return instances


def read_memu_instances() -> List[Dict[str, Any]]:
    """MEmu instances from `memuc listvms` (cached 60 s: called on every screenshot, and memuc can stall ~10 s)."""
    if time.time() - _memu_cache[0] < 60:
        return _memu_cache[1]
    d = find_memu_dir()
    if not d:
        return []
    try:
        out = subprocess.run([str(Path(d) / "memuc.exe"), "listvms"], capture_output=True, env=memuc_env(),
                             text=True, timeout=10, errors="replace").stdout
    except Exception as e:
        print(f"Error running memuc listvms: {e}")
        return []
    _memu_cache[:] = [time.time(), parse_memuc_listvms(out)]
    return _memu_cache[1]


def read_instances() -> List[Dict[str, Any]]:
    """Instances of the selected emulator: dicts with index, name, display_name, adb_port, window_class."""
    if emulator_name() == "ldplayer":
        return read_ldplayer_instances()
    if emulator_name() == "memu":
        return read_memu_instances()
    return [dict(i, window_class="BlueStacksApp") for i in read_bluestacks_instances()]


def find_bluestacks_conf() -> Optional[str]:
    """Return the path of bluestacks.conf, or None if not found."""
    for path in [os.environ.get("BLUESTACKS_CONF", "")] + _CONF_CANDIDATES:
        if path and Path(path).is_file():
            return path
    return None


def find_hd_player() -> Optional[str]:
    """Return the path of HD-Player.exe, or None if not found."""
    env_dir = os.environ.get("BLUESTACKS_DIR")
    candidates = ([str(Path(env_dir) / "HD-Player.exe")] if env_dir else []) + _PLAYER_CANDIDATES
    for path in candidates:
        if Path(path).is_file():
            return path
    return None


def read_bluestacks_instances(conf_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Parse bluestacks.conf into a list of instances, in file order.

    Each entry: {"index", "name", "display_name", "adb_port"}. adb_port is None
    if the conf has no port for that instance. Re-reads only when the file changes,
    because BlueStacks rewrites the port when an instance starts.
    """
    conf_path = conf_path or find_bluestacks_conf()
    if not conf_path:
        return []
    mtime = os.path.getmtime(conf_path)
    cached = _conf_cache.get(conf_path)
    if cached and cached[0] == mtime:
        return cached[1]

    by_name: Dict[str, Dict[str, Any]] = {}
    with open(conf_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _CONF_LINE.match(line.strip())
            if not m:
                continue
            name, key, value = m.groups()
            inst = by_name.setdefault(name, {"name": name, "display_name": name, "adb_port": None})
            if key == "display_name":
                inst["display_name"] = value or name
            elif value.isdigit():
                inst["adb_port"] = int(value)

    # GUESS: index = order of first appearance in the conf (Pie64, Pie64_1, ...).
    instances = list(by_name.values())
    for i, inst in enumerate(instances):
        inst["index"] = i
    _conf_cache[conf_path] = (mtime, instances)
    return instances


def resolve_adb_port(vm_index: int, base_port: int = 5555) -> int:
    """ADB port for an instance: from bluestacks.conf if available, else base_port + 10*index.

    LDPlayer always uses base_port + 2*index (5555, 5557, ...); MEmu 21503 + 10*index."""
    if emulator_name() == "ldplayer":
        return base_port + 2 * vm_index
    if emulator_name() == "memu":
        return 21503 + 10 * vm_index
    instances = read_bluestacks_instances()
    if 0 <= vm_index < len(instances) and instances[vm_index]["adb_port"]:
        return instances[vm_index]["adb_port"]
    # BlueStacks 5 spaces instance ports 10 apart (5555, 5565, 5575, ...)
    return base_port + 10 * vm_index


@dataclass
class BlueStacksConfig:
    """
    Configuration class for BlueStacks controller settings.

    Attributes
    ----------
    adb_path : Optional[str]
        Path to adb.exe. If None, attempts to auto-detect.
    timeout : int
        Default timeout for operations in seconds.
    adb_port_base : int
        Base port for ADB connections. Default is 5555 for BlueStacks.
    """

    adb_path: Optional[str] = None
    timeout: int = 60
    adb_port_base: int = 5555

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "BlueStacksConfig":
        """
        Create a BlueStacksConfig instance from a dictionary.

        Parameters
        ----------
        config_dict : Dict[str, Any]
            Dictionary containing configuration values.

        Returns
        -------
        BlueStacksConfig
            Configured BlueStacksConfig instance.
        """
        return cls(**{k: v for k, v in config_dict.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.

        Returns
        -------
        Dict[str, Any]
            Dictionary representation of the configuration.
        """
        return {
            "adb_path": self.adb_path,
            "timeout": self.timeout,
            "adb_port_base": self.adb_port_base,
        }

    def get_adb_port(self, instance_index: int = 0) -> int:
        """
        Calculate ADB port for a given BlueStacks instance.

        Parameters
        ----------
        instance_index : int, optional
            Index of the BlueStacks instance. Default is 0.
            Order of the instance in bluestacks.conf.

        Returns
        -------
        int
            ADB port number for the instance.
        """
        return resolve_adb_port(instance_index, self.adb_port_base)

    @staticmethod
    def find_adb_path() -> Optional[str]:
        """
        Auto-detect ADB executable path.

        BlueStacks (HD-Adb.exe) and LDPlayer (adb.exe) ship their own adb and start it in the
        background. Two different adb versions keep killing each other's server, so the
        selected emulator's own binary is preferred. Search order:
        1. ADB_PATH environment variable
        2. The emulator's adb: LDPlayer's adb.exe, or BlueStacks HD-Adb.exe (install dir
           from the registry, then default paths)
        3. System PATH
        4. Local platform-tools folder (included in repository)
        5. Android SDK platform-tools directory

        Returns
        -------
        Optional[str]
            Path to adb executable if found, None otherwise.
        """
        if os.environ.get("ADB_PATH"):
            return os.environ["ADB_PATH"]

        candidates = []
        if emulator_name() == "ldplayer":
            ld = find_ldplayer_dir()
            if ld:
                return str(Path(ld) / "adb.exe")
        if emulator_name() == "memu":
            memu = find_memu_dir()
            if memu:
                return str(Path(memu) / "adb.exe")
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\BlueStacks_nxt") as key:
                candidates.append(Path(winreg.QueryValueEx(key, "InstallDir")[0]) / "HD-Adb.exe")
        except (ImportError, OSError):
            pass
        candidates += [
            Path("C:/Program Files/BlueStacks_nxt/HD-Adb.exe"),
            Path("C:/Program Files/BlueStacks/HD-Adb.exe"),
        ]
        for path in candidates:
            if path.exists():
                return str(path)

        adb_in_path = shutil.which("adb")
        if adb_in_path:
            return adb_in_path

        project_root = Path(__file__).resolve().parent.parent
        candidates = [
            project_root / "platform-tools" / "adb.exe",
            Path(os.path.expanduser("~/AppData/Local/Android/Sdk/platform-tools/adb.exe")),
        ]
        for var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
            if os.environ.get(var):
                candidates.append(Path(os.environ[var]) / "platform-tools" / "adb.exe")
        for path in candidates:
            if path.exists():
                return str(path)

        return None
