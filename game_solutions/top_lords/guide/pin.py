# import first: pins MEmu instance 0 so screenshots never call memuc (it can hang 10 s)
import os, sys; os.environ["EMULATOR"] = "memu"; sys.path.insert(0, os.getcwd())
import android_controller.config as _cfg
_I = [{"index": 0, "name": "MEmu", "display_name": "MEmu", "adb_port": 21503, "running": True, "window_class": "subWin"}]
_cfg.read_instances = lambda: _I; _cfg.read_memu_instances = lambda: _I
