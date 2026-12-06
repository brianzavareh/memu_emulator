"""
Configuration management for BlueStacks controller.

This module handles configuration settings, including paths to BlueStacks executables
and default ADB port settings.
"""

import os
import shutil
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, field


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
            For BlueStacks, the first instance typically uses port 5555.

        Returns
        -------
        int
            ADB port number for the instance.
        """
        # BlueStacks typically uses 5555 for the first instance
        # Additional instances may use different ports, but we'll use base + index
        if instance_index == 0:
            return self.adb_port_base
        return self.adb_port_base + instance_index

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
