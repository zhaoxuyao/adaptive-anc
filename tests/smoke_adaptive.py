"""可选的端到端自适应 ANC 冒烟测试（VB-Cable + MME）。

原理：测试脚本通过 MME 向 CABLE Input 播放 220 Hz 小音量正弦波，程序在
CABLE Output 采集误差信号，先自动校准耳机→麦克风的次级路径，再运行
反馈式 FxLMS 自适应降噪。MME 的回路延迟约 190 ms，比 WASAPI 更稳定；
本脚本使用默认的 35% 自适应速度。全程只经过虚拟声卡，不会从真实耳机发声。

运行：
    python tests/smoke_adaptive.py
"""

from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sounddevice as sd
from PIL import ImageGrab

from anc_app import AncApp, DEFAULT_ADAPTIVE_SPEED_PCT, MODE_LABELS
from anc_engine import MODE_ADAPTIVE_FB

FS = 44_100
TONE_HZ = 220.0
TONE_AMPLITUDE = 0.03


def pick_device(devices: list, combo, needle: str):
    for index, device in enumerate(devices):
        if needle.lower() in device.name.lower():
            combo.current(index)
            return device
    raise RuntimeError(f"找不到名称包含 {needle!r} 的设备")


def save_window_screenshot(app: AncApp, path: Path) -> None:
    app.update_idletasks()
    time.sleep(0.15)
    image = ImageGrab.grab()
    scale_x = image.width / app.winfo_screenwidth()
    scale_y = image.height / app.winfo_screenheight()
    left = int(app.winfo_rootx() * scale_x)
    top = int(app.winfo_rooty() * scale_y)
    right = int((app.winfo_rootx() + app.winfo_width()) * scale_x)
    bottom = int((app.winfo_rooty() + app.winfo_height()) * scale_y)
    image.crop((max(left, 0), max(top, 0), min(right, image.width), min(bottom, image.height))).save(path)


def main() -> int:
    app = AncApp()
    app.update()
    exit_code = 1
    generator: sd.OutputStream | None = None
    report: dict[str, object] = {}

    try:
        mme_name = next((api["name"] for api in app._apis if "MME" in api["name"]), None)
        if mme_name is None:
            raise RuntimeError("找不到 MME 接口")
        app.var_api.set(mme_name)
        app._on_api_changed()
        app.update()

        in_dev = pick_device(app._inputs_for_api, app.input_combo, "CABLE Output")
        out_dev = pick_device(app._outputs_for_api, app.output_combo, "CABLE Input")
        if in_dev.hostapi != out_dev.hostapi:
            raise RuntimeError("CABLE 输入输出不在同一 host API")
        app.var_rate.set("44100 Hz")
        app.var_block.set("128 样本")
        app.var_mode.set(MODE_LABELS[MODE_ADAPTIVE_FB])
        app._on_mode_changed()
        if abs(float(app.var_adaptive_speed.get()) - DEFAULT_ADAPTIVE_SPEED_PCT) > 1e-9:
            raise RuntimeError(f"自适应速度默认值不是 {DEFAULT_ADAPTIVE_SPEED_PCT}")

        phase = 0.0
        phase_lock = threading.Lock()
        stopped = {"value": False}

        def generator_callback(outdata, frames, _time_info, status) -> None:  # type: ignore[no-untyped-def]
            if stopped["value"]:
                outdata[:] = 0.0
                return
            nonlocal phase
            with phase_lock:
                start = phase
                phase += frames
            t = (start + np.arange(frames, dtype=np.float64)) / FS
            tone = (TONE_AMPLITUDE * np.sin(2.0 * math.pi * TONE_HZ * t)).astype(np.float32)
            outdata[:, 0] = tone
            outdata[:, 1] = tone

        generator = sd.OutputStream(
            device=out_dev.index,
            samplerate=FS,
            blocksize=1024,
            channels=2,
            dtype="float32",
            latency="low",
            callback=generator_callback,
        )
        generator.start()
        time.sleep(0.25)
        app._start()
        if app._engine is None:
            report["start_error"] = app.status_detail.cget("text")
            raise RuntimeError(str(report["start_error"]))

        def evaluate_and_finish() -> None:
            nonlocal exit_code
            engine = app._engine
            if engine is None:
                report["error"] = "引擎在测量前意外停止：" + str(app.status_detail.cget("text"))
            else:
                mon_in, mon_out, stats = engine.get_monitor()
                report.update(
                    {
                        "callback_error": engine.callback_error,
                        "stream_active": engine.stream_is_active(),
                        "status_events": engine.status_events,
                        "stats": stats,
                        "input_peak": float(np.max(np.abs(mon_in))) if mon_in.size else 0.0,
                        "output_peak": float(np.max(np.abs(mon_out))) if mon_out.size else 0.0,
                        "engine_step": engine.processor.step_size,
                        "mode": engine.config.mode,
                        "pill_running": str(app.pill.cget("text")),
                        "status_running": str(app.status_detail.cget("text")),
                    }
                )
                try:
                    save_window_screenshot(app, ROOT / "ui_adaptive_running.png")
                except Exception as exc:
                    report["screenshot_error"] = f"{type(exc).__name__}: {exc}"
                app._stop()
                report["pill_after_stop"] = str(app.pill.cget("text"))
                report["engine_after_stop"] = app._engine is None
            app.after(500, finish)

        def finish() -> None:
            nonlocal exit_code
            stats = report.get("stats")
            ok = (
                report.get("callback_error") in (None, "")
                and report.get("stream_active") is True
                and isinstance(stats, dict)
                and str(stats.get("adaptive_state", "")) == "adapting"
                and stats.get("calibration_ok") is True
                and float(stats.get("input_rms", 1.0)) < 0.005
                and float(stats.get("attenuation_db", 0.0)) > 12.0
                and float(stats.get("filter_norm", 0.0)) > 0.01
                and report.get("engine_after_stop") is True
                and "待机" in str(report.get("pill_after_stop", ""))
            )
            exit_code = 0 if ok else 1
            print("adaptive loopback report:")
            for key, value in report.items():
                print(f"  {key}: {value}")
            print(f"result: {'PASS' if ok else 'FAIL'}")
            app._on_close()

        app.after(14_000, evaluate_and_finish)
        app.after(
            120,
            lambda: (
                app.lift(),
                app.focus_force(),
                app.attributes("-topmost", True),
            ),
        )
        app.mainloop()
    except Exception as exc:
        print(f"smoke_adaptive failed to run: {type(exc).__name__}: {exc}")
        for key, value in report.items():
            print(f"  {key}: {value}")
        try:
            if app._engine is not None:
                app._engine.stop(fade_wait_s=0.05)
        except Exception:
            pass
        try:
            app.destroy()
        except Exception:
            pass
    finally:
        if generator is not None:
            try:
                generator.stop()
            except Exception:
                pass
            try:
                generator.close()
            except Exception:
                pass
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
