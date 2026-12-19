"""
Emulator instance management (BlueStacks, LDPlayer or MEmu, see config.emulator_name).

BlueStacks: instances and ADB ports come from bluestacks.conf; started with
HD-Player.exe --instance <name> and stopped by closing that process.
LDPlayer: instances come from `ldconsole list2`; started and stopped with
`ldconsole launch/quit --index N`.
MEmu: instances come from `memuc listvms`; started and stopped with `memuc start/stop -i N`.
Creating and deleting instances is still done in the emulator's multi-instance manager.
"""

from typing import List, Optional, Dict, Any
import subprocess
import time
from pathlib import Path
from android_controller.config import (read_bluestacks_instances, read_instances, resolve_adb_port,
                                       find_hd_player, find_ldplayer_dir, find_memu_dir, memuc_env, emulator_name)


class VMManager:
    """
    Manager class for BlueStacks instance operations.

    This class provides a high-level interface for detecting and managing
    BlueStacks instances via ADB. Note that BlueStacks instances must be
    created and started manually through the BlueStacks application.

    Attributes
    ----------
    adb_path : Optional[str]
        Path to adb.exe. If None, attempts to auto-detect.
    """

    def __init__(self, adb_path: Optional[str] = None):
        """
        Initialize the VM Manager.

        Parameters
        ----------
        adb_path : Optional[str], optional
            Path to adb.exe. If None, attempts to auto-detect.
        """
        from android_controller.config import BlueStacksConfig
        self.adb_path = adb_path or BlueStacksConfig.find_adb_path() or "adb"

    def list_vms(self) -> List[Dict[str, Any]]:
        """
        List BlueStacks instances.

        Reads bluestacks.conf when it is found; otherwise lists localhost ADB devices.

        Returns
        -------
        List[Dict[str, Any]]
            Dicts with 'index', 'name', 'display_name', 'port', 'device_id' and 'running'.
        """
        connected = self._adb_devices()
        instances = []
        for inst in read_instances():
            port = resolve_adb_port(inst["index"])
            device_id = f"127.0.0.1:{port}"
            instances.append({
                "index": inst["index"],
                "name": inst["name"],
                "display_name": inst["display_name"],
                "port": str(port),
                "device_id": device_id,
                "running": device_id in connected,
            })
        if instances:
            return instances

        # No bluestacks.conf: fall back to whatever localhost devices ADB sees
        local = [d for d in connected if d.startswith(("127.0.0.1", "localhost"))]
        for idx, device_id in enumerate(local):
            instances.append({
                "index": idx,
                "name": f"{emulator_name()}_{idx}",
                "display_name": f"{emulator_name()}_{idx}",
                "port": device_id.split(":")[-1],
                "device_id": device_id,
                "running": True,
            })
        return instances

    def _adb_devices(self) -> List[str]:
        """Return serials of devices in 'device' state from `adb devices`."""
        try:
            result = subprocess.run([self.adb_path, "devices"], capture_output=True, text=True, timeout=10)
        except Exception as e:
            print(f"Error running adb devices: {e}")
            return []
        lines = result.stdout.strip().split("\n")[1:]  # Skip header
        return [l.split()[0] for l in lines if l.strip().endswith("device")]

    def _instance_name(self, vm_index: int) -> Optional[str]:
        for inst in read_instances():
            if inst["index"] == vm_index:
                return inst["name"]
        print(f"{emulator_name()} instance {vm_index} not found")
        return None

    def _ldconsole(self, *args: str) -> str:
        """Run LDPlayer's ldconsole.exe and return its output ('' on error)."""
        d = find_ldplayer_dir()
        if not d:
            print("ldconsole.exe not found. Set LDPLAYER_DIR to the LDPlayer install folder.")
            return ""
        try:
            return subprocess.run([str(Path(d) / "ldconsole.exe"), *args], capture_output=True,
                                  text=True, timeout=60, errors="replace").stdout.strip()
        except Exception as e:
            print(f"Error running ldconsole {' '.join(args)}: {e}")
            return ""

    def _memuc(self, *args: str) -> str:
        """Run MEmu's memuc.exe and return its output ('' on error). start/stop wait until done."""
        d = find_memu_dir()
        if not d:
            print("memuc.exe not found. Set MEMU_DIR to the MEmu install folder.")
            return ""
        try:
            return subprocess.run([str(Path(d) / "memuc.exe"), *args], capture_output=True, env=memuc_env(),
                                  text=True, timeout=180, errors="replace").stdout.strip()
        except Exception as e:
            print(f"Error running memuc {' '.join(args)}: {e}")
            return ""

    def _player_pids(self, instance_name: str) -> List[int]:
        """PIDs of HD-Player.exe processes running the given instance."""
        # Windows usually hides HD-Player's command line from non-admin processes, so match the
        # window title (the instance's display_name) and use "--instance <name>" only as a backup.
        title = next((i["display_name"] for i in read_bluestacks_instances() if i["name"] == instance_name),
                     instance_name).replace("'", "''")
        ps = (
            "$t = @(Get-Process HD-Player -ErrorAction SilentlyContinue | "
            "Where-Object { $_.MainWindowTitle -eq '" + title + "' } | ForEach-Object { $_.Id }); "
            "$c = @(Get-CimInstance Win32_Process -Filter \"Name='HD-Player.exe'\" | "
            "Where-Object { $_.CommandLine -match '--instance\\s+\"?" + instance_name + "\"?(\\s|$)' } | "
            "ForEach-Object { $_.ProcessId }); "
            "$t + $c | Sort-Object -Unique"
        )
        try:
            result = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                                    capture_output=True, text=True, timeout=15)
        except Exception as e:
            print(f"Error listing HD-Player processes: {e}")
            return []
        return [int(x) for x in result.stdout.split() if x.isdigit()]

    def get_vm_info(self, vm_index: int) -> Optional[Dict[str, Any]]:
        """
        Get detailed information about a specific BlueStacks instance.

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance.

        Returns
        -------
        Optional[Dict[str, Any]]
            Dictionary containing instance information, or None if not found.
        """
        vms = self.list_vms()
        for vm in vms:
            if vm.get("index") == vm_index:
                return vm
        return None

    def create_vm(self, vm_name: Optional[str] = None) -> Optional[int]:
        """
        Create a new BlueStacks instance.

        Note: BlueStacks instances must be created manually through the
        BlueStacks application. This method is provided for API compatibility
        but will always return None.

        Parameters
        ----------
        vm_name : Optional[str], optional
            Name for the new instance (not used, for compatibility only).

        Returns
        -------
        Optional[int]
            Always returns None. Create instances manually in BlueStacks.
        """
        print("Note: BlueStacks instances must be created manually through the BlueStacks application.")
        return None

    def start_vm(self, vm_index: int) -> bool:
        """
        Launch a BlueStacks instance with HD-Player.exe --instance <name>.

        Does not wait for boot; use wait_for_vm_ready for that.

        Parameters
        ----------
        vm_index : int
            Index of the instance in bluestacks.conf.

        Returns
        -------
        bool
            True if the instance was already running or HD-Player was launched.
        """
        name = self._instance_name(vm_index)
        if name is None:
            return False
        if emulator_name() == "ldplayer":
            if self._ldconsole("isrunning", "--index", str(vm_index)) != "running":
                self._ldconsole("launch", "--index", str(vm_index))
            return True
        if emulator_name() == "memu":
            # memuc isvmrunning says "Not Running" for a running VM when unelevated, so ask adb.
            if not self.is_vm_running(vm_index):
                self._memuc("start", "-i", str(vm_index), "-t")  # -t: return now, don't wait for boot
            return True
        if self.is_vm_running(vm_index) or self._player_pids(name):
            return True
        player = find_hd_player()
        if not player:
            print("HD-Player.exe not found. Set BLUESTACKS_DIR to the BlueStacks install folder.")
            return False
        try:
            subprocess.Popen([player, "--instance", name])
            return True
        except Exception as e:
            print(f"Error starting BlueStacks instance {name}: {e}")
            return False

    def stop_vm(self, vm_index: int, timeout: int = 30) -> bool:
        """
        Stop a BlueStacks instance by closing its HD-Player.exe window.

        Asks the window to close first, and force-kills it if it is still open after timeout seconds.

        Parameters
        ----------
        vm_index : int
            Index of the instance in bluestacks.conf.
        timeout : int, optional
            Seconds to wait for a normal close before force-killing. Default is 30
            (BlueStacks can take ~20 s to shut down cleanly).

        Returns
        -------
        bool
            True if no HD-Player process for the instance is left.
        """
        name = self._instance_name(vm_index)
        if name is None:
            return False
        if emulator_name() == "ldplayer":
            self._ldconsole("quit", "--index", str(vm_index))
            deadline = time.time() + timeout
            while self._ldconsole("isrunning", "--index", str(vm_index)) == "running" and time.time() < deadline:
                time.sleep(1)
            return self._ldconsole("isrunning", "--index", str(vm_index)) != "running"
        if emulator_name() == "memu":
            self._memuc("stop", "-i", str(vm_index))
            deadline = time.time() + timeout
            while self.is_vm_running(vm_index) and time.time() < deadline:
                time.sleep(1)
            return not self.is_vm_running(vm_index)
        pids = self._player_pids(name)
        for pid in pids:
            subprocess.run(["taskkill", "/PID", str(pid)], capture_output=True)
        # Track the PIDs themselves: the window title disappears well before the process exits.
        deadline = time.time() + timeout
        while self._alive(pids) and time.time() < deadline:
            time.sleep(1)
        for pid in self._alive(pids):
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        time.sleep(1)
        return not self._alive(pids)

    @staticmethod
    def _alive(pids: List[int]) -> List[int]:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq HD-Player.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True).stdout
        running = {int(row.split('","')[1]) for row in out.splitlines() if row.count('","') >= 1}
        return [p for p in pids if p in running]

    def delete_vm(self, vm_index: int) -> bool:
        """
        Delete a BlueStacks instance.

        Note: BlueStacks instances must be deleted manually through the
        BlueStacks application. This method is provided for API compatibility
        but does not actually delete the instance.

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance.

        Returns
        -------
        bool
            Always returns True (for compatibility).
        """
        print("Note: BlueStacks instances must be deleted manually through the BlueStacks application.")
        return True

    def is_vm_running(self, vm_index: int, adb_manager=None, adb_port_base: int = 5555) -> bool:
        """
        Check if a BlueStacks instance is currently running via ADB.

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance to check.
        adb_manager : Optional[object], optional
            ADBManager instance to use for checking connectivity.
            If provided, will check ADB connectivity.
        adb_port_base : int, optional
            Base ADB port number. Default is 5555 for BlueStacks.

        Returns
        -------
        bool
            True if instance is running and accessible via ADB, False otherwise.
        """
        if adb_manager is not None:
            try:
                devices = adb_manager.get_connected_devices()
                port = resolve_adb_port(vm_index, adb_port_base)
                device_address = f"127.0.0.1:{port}"
                return device_address in devices
            except Exception:
                pass
        
        # Fallback: check directly via ADB
        try:
            result = subprocess.run(
                [self.adb_path, "devices"],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode == 0:
                port = resolve_adb_port(vm_index, adb_port_base)
                device_address = f"127.0.0.1:{port}"
                return device_address in result.stdout
        except Exception:
            pass
        return False

    def wait_for_vm_ready(self, vm_index: int, timeout: int = 60, adb_port_base: int = 5555) -> bool:
        """
        Wait for a BlueStacks instance to be ready (booted and responsive via ADB).

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance.
        timeout : int, optional
            Maximum time to wait in seconds. Default is 60.
        adb_port_base : int, optional
            Base ADB port number. Default is 5555.

        Returns
        -------
        bool
            True if instance is ready within timeout, False otherwise.
        """
        start_time = time.time()
        while time.time() - start_time < timeout:
            # Re-read each time: BlueStacks may write a new port to the conf while booting
            serial = f"127.0.0.1:{resolve_adb_port(vm_index, adb_port_base)}"
            try:
                # A freshly launched instance is not listed by adb until we connect to it
                subprocess.run([self.adb_path, "connect", serial], capture_output=True, text=True, timeout=5)
                result = subprocess.run(
                    [self.adb_path, "-s", serial, "shell", "getprop", "sys.boot_completed"],
                    capture_output=True, text=True, timeout=5
                )
                if result.returncode == 0 and result.stdout.strip() == "1":
                    return True
            except Exception:
                pass
            time.sleep(2)

        return False
