"""Offline checks for the LDPlayer backend (EMULATOR=ldplayer). Run: python -m pytest tests/test_ldplayer.py"""

import os
import sys
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from android_controller import config
from android_controller.vm_manager import VMManager

LIST2 = "0,LDPlayer,6164162,35398174,1,203152,97052,1920,1080,280\n2,Farm,0,0,0,-1,-1,1080,1920,420\r\n"
LD = mock.patch.dict(os.environ, {"EMULATOR": "ldplayer"})


def test_parse_list2_and_ports():
    insts = config.parse_ldconsole_list2(LIST2)
    assert [(i["index"], i["name"], i["running"], i["adb_port"]) for i in insts] == \
        [(0, "LDPlayer", True, 5555), (2, "Farm", False, 5559)]
    assert insts[0]["window_class"] == "RenderWindow"
    with LD:
        assert [config.resolve_adb_port(i) for i in (0, 1, 2)] == [5555, 5557, 5559]


def test_default_is_bluestacks_and_bad_name_fails():
    with mock.patch.dict(os.environ, {}, clear=True):
        assert config.emulator_name() == "bluestacks"
    with mock.patch.dict(os.environ, {"EMULATOR": "memu"}):
        try:
            config.emulator_name()
            assert False, "expected ValueError"
        except ValueError:
            pass


def test_prefers_ldplayer_adb():
    env = {k: v for k, v in os.environ.items() if k != "ADB_PATH"}
    with mock.patch.dict(os.environ, dict(env, EMULATOR="ldplayer"), clear=True), \
         mock.patch.object(config, "find_ldplayer_dir", return_value="C:/LDPlayer/LDPlayer9"):
        assert config.BlueStacksConfig.find_adb_path().replace("\\", "/") == "C:/LDPlayer/LDPlayer9/adb.exe"


def test_start_and_stop_use_ldconsole():
    vm = VMManager(adb_path="adb")
    calls = []

    def fake(*args):
        calls.append(args)
        return {"isrunning": "stop"}.get(args[0], "")

    with LD, mock.patch("android_controller.vm_manager.read_instances",
                        return_value=config.parse_ldconsole_list2(LIST2)), \
         mock.patch.object(vm, "_ldconsole", side_effect=fake):
        assert vm.start_vm(2)
        assert ("launch", "--index", "2") in calls
        assert vm.stop_vm(2, timeout=1)
        assert ("quit", "--index", "2") in calls
        assert not vm.start_vm(7)  # unknown instance
