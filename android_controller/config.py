"""
Configuration management for BlueStacks controller.

This module handles configuration settings, including paths to BlueStacks executables
and default ADB port settings.
"""

import os
import re
import shutil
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
    """ADB port for an instance: from bluestacks.conf if available, else base_port + 10*index."""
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

        BlueStacks ships its own adb (HD-Adb.exe) and starts it in the background.
        Two different adb versions keep killing each other's server, so BlueStacks'
        own binary is preferred. Search order:
        1. ADB_PATH environment variable
        2. BlueStacks HD-Adb.exe (install dir from the registry, then default paths)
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
