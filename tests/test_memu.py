"""Offline checks for the MEmu backend (EMULATOR=memu). Run: python -m pytest tests/test_memu.py"""

import os
import sys
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from android_controller import config
from android_controller.vm_manager import VMManager

LISTVMS = "0,MEmu,3410394,1,10236\r\n1,MEmu_1,0,0,0\n2,Farm,0,0,0,1234567\n"
MEMU = mock.patch.dict(os.environ, {"EMULATOR": "memu"})


def test_parse_listvms_and_ports():
    insts = config.parse_memuc_listvms(LISTVMS)
    assert [(i["index"], i["name"], i["running"], i["adb_port"]) for i in insts] == \
        [(0, "MEmu", True, 21503), (1, "MEmu_1", False, 21513), (2, "Farm", False, 21523)]
    with MEMU:
        assert [config.resolve_adb_port(i) for i in (0, 1, 2)] == [21503, 21513, 21523]


def test_prefers_memu_adb():
    env = {k: v for k, v in os.environ.items() if k != "ADB_PATH"}
    with mock.patch.dict(os.environ, dict(env, EMULATOR="memu"), clear=True), \
         mock.patch.object(config, "find_memu_dir", return_value="C:/Program Files/Microvirt/MEmu"):
        assert config.BlueStacksConfig.find_adb_path().replace("\\", "/") == "C:/Program Files/Microvirt/MEmu/adb.exe"


def test_start_and_stop_use_memuc():
    vm = VMManager(adb_path="adb")
    calls = []

    def fake(*args):
        calls.append(args)
        return "Not Running" if args[0] == "isvmrunning" else ""

    with MEMU, mock.patch("android_controller.vm_manager.read_instances",
                          return_value=config.parse_memuc_listvms(LISTVMS)), \
         mock.patch.object(vm, "_memuc", side_effect=fake):
        assert vm.start_vm(1)
        assert ("start", "-i", "1", "-t") in calls
        assert vm.stop_vm(1)
        assert ("stop", "-i", "1") in calls
        assert not vm.start_vm(7)  # unknown instance
