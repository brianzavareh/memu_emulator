"""
ADB (Android Debug Bridge) management module.

This module handles ADB connections and operations for BlueStacks and LDPlayer instances.
"""

from typing import Optional, List, Tuple, Dict
import subprocess
import time
import os
import io
import socket

import adbutils
import cv2
import numpy as np
from PIL import Image

from android_controller.window_capture import capture_window

# One adbutils device per serial, shared by every manager. adbutils talks to the
# adb server over a socket, so no adb.exe process is spawned per tap/screenshot.
_devices: Dict[str, adbutils.AdbDevice] = {}


def get_device(adb_path: str, serial: str) -> adbutils.AdbDevice:
    """Return a cached adbutils device for serial, connecting on first use."""
    dev = _devices.get(serial)
    if dev is None:
        # If no adb server is running, adbutils starts one with this binary instead of its own bundled adb.
        os.environ["ADBUTILS_ADB_PATH"] = adb_path
        adbutils.adb.connect(serial, timeout=10)
        dev = _devices[serial] = adbutils.adb.device(serial)
    return dev


def run_shell(adb_path: str, serial: str, command: str, timeout: float = 30) -> adbutils.ShellReturn:
    """Run a shell command, reconnecting once if the cached connection went stale."""
    try:
        return get_device(adb_path, serial).shell2(command, timeout=timeout)
    except (adbutils.AdbError, OSError):
        _devices.pop(serial, None)
        return get_device(adb_path, serial).shell2(command, timeout=timeout)


def exec_out(adb_path: str, serial: str, command: str, timeout: float = 30) -> bytes:
    """Binary-safe equivalent of `adb exec-out <command>` (no pty, no CRLF mangling)."""
    def _run() -> bytes:
        c = get_device(adb_path, serial).open_transport(timeout=timeout)
        try:
            c.send_command("exec:" + command)
            c.check_okay()
            # Not read_until_close(): it appends 4 KB at a time (quadratic) and made screenshots take seconds.
            c.conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
            chunks = []
            while chunk := c.conn.recv(1 << 20):
                chunks.append(chunk)
            return b"".join(chunks)
        finally:
            c.close()
    try:
        return _run()
    except (adbutils.AdbError, OSError):
        _devices.pop(serial, None)
        return _run()


class ADBManager:
    """
    Manager class for ADB operations with BlueStacks instances.

    This class provides methods to connect to BlueStacks instances via ADB and execute
    ADB commands.

    Attributes
    ----------
    adb_path : Optional[str]
        Path to adb.exe. If None, assumes adb is in PATH.
    """

    def __init__(self, adb_path: Optional[str] = None):
        """
        Initialize the ADB Manager.

        Parameters
        ----------
        adb_path : Optional[str], optional
            Path to adb.exe. If None, attempts to auto-detect ADB.
        """
        from android_controller.config import BlueStacksConfig
        self.adb_path = adb_path or BlueStacksConfig.find_adb_path() or "adb"
        self.window_capture = True  # take_screenshot_image grabs the BlueStacks window when it can
        self._screen_sizes: Dict[int, Optional[Tuple[int, int]]] = {}

    def get_adb_port(self, vm_index: int, base_port: int = 5555) -> int:
        """
        Calculate ADB port for a given BlueStacks instance.

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance.
        base_port : int, optional
            Base port number. Default is 5555 (BlueStacks default).

        Returns
        -------
        int
            ADB port number for the instance.
        """
        from android_controller.config import resolve_adb_port
        return resolve_adb_port(vm_index, base_port)

    def connect(self, vm_index: int, base_port: int = 5555) -> bool:
        """
        Connect to a BlueStacks instance via ADB.

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance.
        base_port : int, optional
            Base port number. Default is 5555.

        Returns
        -------
        bool
            True if connection successful, False otherwise.
        """
        serial = f"127.0.0.1:{self.get_adb_port(vm_index, base_port)}"
        _devices.pop(serial, None)
        try:
            get_device(self.adb_path, serial).get_state()
            return True
        except Exception as e:
            print(f"Error connecting to VM {vm_index} via ADB: {e}")
            return False

    def disconnect(self, vm_index: int, base_port: int = 5555) -> bool:
        """
        Disconnect from a BlueStacks instance via ADB.

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance.
        base_port : int, optional
            Base port number. Default is 5555.

        Returns
        -------
        bool
            True if disconnection successful, False otherwise.
        """
        serial = f"127.0.0.1:{self.get_adb_port(vm_index, base_port)}"
        _devices.pop(serial, None)
        try:
            adbutils.adb.disconnect(serial)
            return True
        except Exception as e:
            print(f"Error disconnecting from VM {vm_index} via ADB: {e}")
            return False

    def execute_command(self, vm_index: int, command: str, base_port: int = 5555) -> Optional[str]:
        """
        Execute an ADB shell command on a BlueStacks instance.

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance.
        command : str
            ADB shell command to execute.
        base_port : int, optional
            Base port number. Default is 5555.

        Returns
        -------
        Optional[str]
            Command output, or None if execution failed.
        """
        serial = f"127.0.0.1:{self.get_adb_port(vm_index, base_port)}"
        try:
            result = run_shell(self.adb_path, serial, command)
            if result.returncode == 0:
                return result.output.strip()
            else:
                print(f"ADB command failed: {result.output}")
                return None
        except Exception as e:
            print(f"Error executing ADB command on VM {vm_index}: {e}")
            return None

    def install_apk(self, vm_index: int, apk_path: str, base_port: int = 5555) -> bool:
        """
        Install an APK on a BlueStacks instance.

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance.
        apk_path : str
            Path to the APK file to install.
        base_port : int, optional
            Base port number. Default is 5555.

        Returns
        -------
        bool
            True if installation successful, False otherwise.
        """
        port = self.get_adb_port(vm_index, base_port)
        try:
            result = subprocess.run(
                [self.adb_path, "-s", f"127.0.0.1:{port}", "install", apk_path],
                capture_output=True,
                text=True,
                timeout=120
            )
            return "Success" in result.stdout or result.returncode == 0
        except Exception as e:
            print(f"Error installing APK on VM {vm_index}: {e}")
            return False

    def get_connected_devices(self) -> List[str]:
        """
        Get list of connected ADB devices.

        Returns
        -------
        List[str]
            List of device identifiers.
        """
        try:
            result = subprocess.run(
                [self.adb_path, "devices"],
                capture_output=True,
                text=True,
                timeout=10
            )
            devices = []
            for line in result.stdout.split("\n")[1:]:  # Skip header
                if line.strip() and "device" in line:
                    devices.append(line.split()[0])
            return devices
        except Exception as e:
            print(f"Error getting connected devices: {e}")
            return []

    def wait_for_device(self, vm_index: int, timeout: int = 60, base_port: int = 5555) -> bool:
        """
        Wait for a BlueStacks instance to be available via ADB.

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance.
        timeout : int, optional
            Maximum time to wait in seconds. Default is 60.
        base_port : int, optional
            Base port number. Default is 5555.

        Returns
        -------
        bool
            True if device becomes available, False otherwise.
        """
        port = self.get_adb_port(vm_index, base_port)
        device_address = f"127.0.0.1:{port}"
        start_time = time.time()

        while time.time() - start_time < timeout:
            devices = self.get_connected_devices()
            if device_address in devices:
                return True
            time.sleep(2)

        return False

    def take_screenshot(self, vm_index: int, save_path: Optional[str] = None, base_port: int = 5555) -> Optional[str]:
        """
        Take a screenshot of the BlueStacks instance screen.

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance.
        save_path : Optional[str], optional
            Local path to save the PNG to. A path starting with "/" (or None, which
            means /sdcard/screenshot.png) is written on the device instead.
        base_port : int, optional
            Base port number. Default is 5555.

        Returns
        -------
        Optional[str]
            Path to the saved screenshot file, or None if failed.
        """
        if save_path and not save_path.startswith("/"):
            data = self.take_screenshot_bytes(vm_index, base_port)
            if not data:
                return None
            with open(save_path, "wb") as f:
                f.write(data)
            return save_path

        device_path = save_path or "/sdcard/screenshot.png"
        return device_path if self.execute_command(vm_index, f"screencap -p {device_path}", base_port) is not None else None

    def _wake(self, serial: str) -> None:
        # KEYCODE_WAKEUP nudges BlueStacks to refresh its framebuffer; it never changes app state.
        try:
            run_shell(self.adb_path, serial, "input keyevent KEYCODE_WAKEUP", timeout=5)
        except Exception:
            pass

    def take_screenshot_bytes(self, vm_index: int, base_port: int = 5555, refresh_display: bool = True) -> Optional[bytes]:
        """
        Take a screenshot and return it as PNG bytes, streamed straight into memory.

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance.
        base_port : int, optional
            Base port number. Default is 5555.
        refresh_display : bool, optional
            Send KEYCODE_WAKEUP first (costs one extra round trip). Default is True.

        Returns
        -------
        Optional[bytes]
            Screenshot image as PNG bytes, or None if failed.
        """
        serial = f"127.0.0.1:{self.get_adb_port(vm_index, base_port)}"
        if refresh_display:
            self._wake(serial)
        deadline = time.time() + 1.5  # black frames come in runs on MEmu (18 of 20 seen), ~0.2 s each
        while True:
            try:
                data = exec_out(self.adb_path, serial, "screencap -p", timeout=10)
            except Exception as e:
                print(f"Error taking screenshot on VM {vm_index}: {e}")
                return None
            if not data.startswith(b"\x89PNG"):
                print(f"Screenshot failed: {data[:200]!r}")
                return None
            # MEmu returns an all-black frame about half the time; those PNGs are tiny, so only check small ones.
            if len(data) > 50_000 or cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE).any():
                return data
            if time.time() > deadline:
                return data

    def take_screenshot_image(self, vm_index: int, base_port: int = 5555, refresh_display: bool = True) -> Optional[Image.Image]:
        """
        Screenshot as a PIL Image (RGBA) at the device resolution.

        On Windows it grabs the BlueStacks window directly (~50 ms, see window_capture) and
        falls back to ADB when the window is minimized or missing. Set window_capture = False
        to always use ADB. Over ADB, PNG `screencap -p` (~0.25 s at 1920x1080) beats raw
        screencap (~0.4-0.6 s): the 8 MB raw frame costs more to move than PNG to encode.

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance.
        base_port : int, optional
            Base port number. Default is 5555.
        refresh_display : bool, optional
            Send KEYCODE_WAKEUP first (costs one extra round trip). Default is True.

        Returns
        -------
        Optional[Image.Image]
            Screenshot as an RGBA PIL Image, or None if failed.
        """
        if self.window_capture:
            from android_controller.config import read_instances
            inst = next((i for i in read_instances() if i["index"] == vm_index), None)
            if inst:
                if vm_index not in self._screen_sizes:
                    self._screen_sizes[vm_index] = self.get_screen_size(vm_index, base_port)
                size = self._screen_sizes[vm_index]
                img = size and capture_window(inst["display_name"], size, inst["window_class"])
                if img:
                    return img
        data = self.take_screenshot_bytes(vm_index, base_port, refresh_display)
        return Image.open(io.BytesIO(data)).convert("RGBA") if data else None

    def get_screen_size(self, vm_index: int, base_port: int = 5555) -> Optional[Tuple[int, int]]:
        """
        Get the screen size (width, height) of the BlueStacks instance.

        Parameters
        ----------
        vm_index : int
            Index of the BlueStacks instance.
        base_port : int, optional
            Base port number. Default is 5555.

        Returns
        -------
        Optional[Tuple[int, int]]
            Tuple of (width, height), or None if failed.
        """
        result = self.execute_command(vm_index, "wm size", base_port)
        if result:
            try:
                # Parse output like "Physical size: 1920x1080"
                size_str = result.split(":")[-1].strip()
                width, height = map(int, size_str.split("x"))
                return (width, height)
            except (ValueError, IndexError):
                pass
        return None
