"""可选的端到端冒烟测试：用 VB-Cable 虚拟声卡验证真实音频流与界面联动。

前置条件：系统已安装 VB-Audio Virtual Cable（设备名包含 CABLE Input / CABLE Output）。
原理：测试脚本向 CABLE Input 播放一个 440 Hz 小音量正弦波；程序从 CABLE Output
采集，反相后写回 CABLE Input（虚拟线内部形成负反馈环，环路增益小于 1）。全程
不会从真实耳机输出声音。运行期间程序会显示实时波形与频谱并保存截图。

运行：
    python tests/smoke_loopback.py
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

from anc_app import AncApp, MODE_LABELS
from anc_engine import MODE_FIXED

FS = 48_000
TONE_HZ = 440.0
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
        in_dev = pick_device(app._inputs_for_api, app.input_combo, "CABLE Output")
        out_dev = pick_device(app._outputs_for_api, app.output_combo, "CABLE Input")
        if app.var_rate.get() != "48000 Hz" or app.var_block.get() != "128 样本":
            raise RuntimeError(f"意外的默认传输参数：{app.var_rate.get()} / {app.var_block.get()}")
        if in_dev.hostapi != out_dev.hostapi:
            raise RuntimeError("CABLE 输入输出不在同一 host API")

        gain = 0.40
        app.var_gain.set(gain * 100.0)
        app._on_gain_changed(gain * 100.0)
        app.var_filters.set(False)
        # 该冒烟脚本针对固定反相模式；默认模式已经是自适应 ANC。
        app.var_mode.set(MODE_LABELS[MODE_FIXED])
        app._on_mode_changed()

        phase = 0.0
        phase_lock = threading.Lock()

        def generator_callback(outdata, frames, _time_info, status) -> None:  # type: ignore[no-untyped-def]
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
        time.sleep(0.2)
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
                x = mon_in.astype(np.float64)
                y = mon_out.astype(np.float64)
                active = np.abs(x) > 1e-4
                correlation = (
                    float(np.corrcoef(x[active], y[active])[0, 1]) if int(active.sum()) > 20 else None
                )
                report.update(
                    {
                        "callback_error": engine.callback_error,
                        "stream_active": engine.stream_is_active(),
                        "status_events": engine.status_events,
                        "stats": stats,
                        "input_peak": float(np.max(np.abs(x))),
                        "output_peak": float(np.max(np.abs(y))),
                        "correlation_in_out": correlation,
                        "gain": engine.processor.gain,
                        "filters_enabled": engine.processor.filters_enabled,
                    }
                )
                try:
                    save_window_screenshot(app, ROOT / "ui_running.png")
                except Exception as exc:  # 截图失败不影响音频判定
                    report["screenshot_error"] = f"{type(exc).__name__}: {exc}"
                app._stop()
                report["pill_after_stop"] = str(app.pill.cget("text"))
                report["engine_after_stop"] = app._engine is None

            app.after(450, finish)

        def finish() -> None:
            nonlocal exit_code
            requirement_ok = (
                report.get("callback_error") in (None, "")
                and report.get("stream_active") is True
                and isinstance(report.get("stats"), dict)
                and float(report["stats"].get("input_rms", 0.0)) > 0.005  # type: ignore[index]
                and float(report["stats"].get("output_rms", 0.0)) > 0.002  # type: ignore[index]
                and isinstance(report.get("correlation_in_out"), float)
                and float(report["correlation_in_out"]) < -0.99  # type: ignore[arg-type]
                and report.get("engine_after_stop") is True
                and "降噪中" not in str(report.get("pill_after_stop", ""))
                and "待机" in str(report.get("pill_after_stop", ""))
            )
            exit_code = 0 if requirement_ok else 1
            print("loopback report:")
            for key, value in report.items():
                print(f"  {key}: {value}")
            print(f"result: {'PASS' if requirement_ok else 'FAIL'}")
            app._on_close()

        app.after(2600, evaluate_and_finish)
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
        print(f"smoke_loopback failed to run: {type(exc).__name__}: {exc}")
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
