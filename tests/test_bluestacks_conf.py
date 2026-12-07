"""Offline checks for bluestacks.conf parsing and HD-Player start/stop. Run: python -m pytest tests/test_bluestacks_conf.py"""

import os
import sys
import tempfile
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from android_controller import config
from android_controller.vm_manager import VMManager

SAMPLE_CONF = '''bst.installed_images="Pie64,Rvc64"
bst.instance.Pie64.display_name="BlueStacks App Player"
bst.instance.Pie64.status.adb_port="5555"
bst.instance.Pie64_1.display_name="Farm 2"
bst.instance.Pie64_1.status.adb_port="5565"
bst.instance.Rvc64.display_name="Android 11"
bst.instance.Rvc64.status.adb_port="5585"
bst.instance.Rvc64_2.display_name="No port yet"
'''


def _write_conf():
    f = tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False)
    f.write(SAMPLE_CONF)
    f.close()
    return f.name


def test_parse_and_ports():
    path = _write_conf()
    with mock.patch.dict(os.environ, {"BLUESTACKS_CONF": path}):
        insts = config.read_bluestacks_instances()
        assert [i["name"] for i in insts] == ["Pie64", "Pie64_1", "Rvc64", "Rvc64_2"]
        assert insts[1]["display_name"] == "Farm 2"
        assert [config.resolve_adb_port(i) for i in range(4)] == [5555, 5565, 5585, 5585]  # last: no port -> 5555+30
        assert config.BlueStacksConfig().get_adb_port(2) == 5585
        assert config.resolve_adb_port(9) == 5645  # unknown index -> fallback


def test_fallback_without_conf():
    with mock.patch.object(config, "find_bluestacks_conf", return_value=None):
        assert config.resolve_adb_port(0) == 5555
        assert config.resolve_adb_port(2) == 5575


def test_start_and_stop_use_instance_name():
    path = _write_conf()
    vm = VMManager(adb_path="adb")
    with mock.patch.dict(os.environ, {"BLUESTACKS_CONF": path}), \
         mock.patch("android_controller.vm_manager.find_hd_player", return_value="HD-Player.exe"), \
         mock.patch.object(vm, "is_vm_running", return_value=False), \
         mock.patch.object(vm, "_player_pids", side_effect=[[], [123]]), \
         mock.patch.object(vm, "_alive", side_effect=[[123], [], [], []]), \
         mock.patch("android_controller.vm_manager.time.sleep"), \
         mock.patch("android_controller.vm_manager.subprocess") as sp:
        assert vm.start_vm(1)
        sp.Popen.assert_called_once_with(["HD-Player.exe", "--instance", "Pie64_1"])
        assert vm.stop_vm(1, timeout=5)
        sp.run.assert_called_once_with(["taskkill", "/PID", "123"], capture_output=True)
        assert not vm.start_vm(99)


if __name__ == "__main__":
    test_parse_and_ports()
    test_fallback_without_conf()
    test_start_and_stop_use_instance_name()
    print("ok")
