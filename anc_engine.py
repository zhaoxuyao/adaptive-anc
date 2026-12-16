"""实时主动降噪的音频引擎。

只依赖 numpy 与 sounddevice：

    固定模式：麦克风 -> 高通/低通 -> 反相(-1) -> 增益/左右平衡 -> 限幅 -> 耳机
    自适应模式：先播放短促探测噪声校准次级路径，再用 FxLMS 更新 FIR 控制器。
    双麦前馈模式使用输入设备的前两个声道（ch0 参考麦克风，ch1 误差麦克风）。

降噪效果取决于麦克风与耳机的声学位置、系统延迟和音量匹配。本引擎在
软件层面尽可能缩短处理链路，并提供淡入淡出、输出限幅和过载提示来
降低啸叫与爆音风险，但无法替代专用的硬件 ANC 芯片。
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import sounddevice as sd

from adaptive_anc import (
    DEFAULT_LENGTH as DEFAULT_ADAPTIVE_LENGTH,
    DEFAULT_STEP as DEFAULT_ADAPTIVE_STEP,
    MODE_FEEDBACK,
    MODE_FEEDFORWARD,
    AdaptiveAncProcessor,
)

__all__ = [
    "AudioDevice",
    "AncAudioEngine",
    "EngineConfig",
    "MODE_ADAPTIVE_FB",
    "MODE_ADAPTIVE_FF",
    "MODE_FIXED",
    "NoiseCancelProcessor",
    "enumerate_audio_devices",
    "friendly_audio_error",
]

DEFAULT_SAMPLE_RATE = 48_000
DEFAULT_BLOCK_SIZE = 128
DEFAULT_GAIN = 0.70
DEFAULT_HP_HZ = 30.0
DEFAULT_LP_HZ = 8_000.0
LIMIT_LEVEL = 0.95
MIN_GAIN = 0.0
MAX_GAIN = 1.5
FADE_TAU = 0.008          # 开关时的淡入淡出时间常数（秒）
PARAM_TAU = 0.035         # 增益/平衡参数平滑时间常数（秒）
MONITOR_SECONDS = 0.09
DISPLAY_SAMPLE_FORMAT = "float32"
MODE_FIXED = "fixed"
MODE_ADAPTIVE_FB = "adaptive_fb"
MODE_ADAPTIVE_FF = "adaptive_ff"
VALID_MODES = (MODE_FIXED, MODE_ADAPTIVE_FB, MODE_ADAPTIVE_FF)


@dataclass(frozen=True)
class AudioDevice:
    """一条 PortAudio 设备记录（输入和输出方向共用一个索引空间）。"""

    index: int
    name: str
    hostapi: int
    hostapi_name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float

    @property
    def is_input(self) -> bool:
        return self.max_input_channels > 0

    @property
    def is_output(self) -> bool:
        return self.max_output_channels > 0


def enumerate_audio_devices() -> tuple[list[dict[str, Any]], list[AudioDevice]]:
    """返回 (hostapi 列表, 所有设备)。设备名保持系统原始名称。"""

    hostapis = [dict(api) for api in sd.query_hostapis()]
    devices: list[AudioDevice] = []
    for index, raw in enumerate(sd.query_devices()):
        api_index = int(raw["hostapi"])
        api_name = hostapis[api_index]["name"] if 0 <= api_index < len(hostapis) else "未知接口"
        devices.append(
            AudioDevice(
                index=index,
                name=str(raw["name"]).strip(),
                hostapi=api_index,
                hostapi_name=str(api_name),
                max_input_channels=int(raw["max_input_channels"]),
                max_output_channels=int(raw["max_output_channels"]),
                default_samplerate=float(raw["default_samplerate"]),
            )
        )
    return hostapis, devices


def friendly_audio_error(exc: BaseException) -> str:
    """把 PortAudio 的英文错误翻译成可以照着处理的提示。"""

    raw = str(exc)
    lower = raw.lower()
    if "invalid sample rate" in lower:
        return "设备不支持当前采样率。请改选 44100 或 48000；仍失败时换一个音频接口（推荐 Windows WASAPI）。"
    if "invalid device" in lower or "device unavailable" in lower:
        return "音频设备不可用。请确认耳机/麦克风已插好、未被独占，然后点“刷新设备”重试。"
    if "invalid number of channels" in lower:
        return "设备不支持需要的声道数。请换一个输入或输出设备，或改选其他音频接口。"
    if "illegal combination of i/o devices" in lower:
        return "麦克风与耳机不属于同一个音频接口，无法同时打开。请切换到同一接口下的设备后重试。"
    if "device is busy" in lower or "exclusive" in lower:
        return "设备被其他程序占用。请关闭占用麦克风/耳机的程序，或改选共享模式的 WASAPI/MME 设备。"
    if "unanticipated host error" in lower:
        return "Windows 音频驱动返回错误。请尝试切换音频接口（MME / WASAPI）、重新插拔耳机，或检查麦克风隐私权限。"
    return f"{type(exc).__name__}: {raw}"


def _design_highpass(sample_rate: int, cutoff_hz: float, q: float = 0.70710678) -> tuple[float, float, float, float, float]:
    w0 = 2.0 * math.pi * cutoff_hz / sample_rate
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha
    b0 = (1.0 + cos_w0) / 2.0 / a0
    b1 = -(1.0 + cos_w0) / a0
    b2 = b0
    a1 = -2.0 * cos_w0 / a0
    a2 = (1.0 - alpha) / a0
    return b0, b1, b2, a1, a2


def _design_lowpass(sample_rate: int, cutoff_hz: float, q: float = 0.70710678) -> tuple[float, float, float, float, float]:
    w0 = 2.0 * math.pi * cutoff_hz / sample_rate
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha
    b0 = (1.0 - cos_w0) / 2.0 / a0
    b1 = (1.0 - cos_w0) / a0
    b2 = b0
    a1 = -2.0 * cos_w0 / a0
    a2 = (1.0 - alpha) / a0
    return b0, b1, b2, a1, a2


class Biquad:
    """二阶 IIR 节（转置直接 II 型），逐样本处理。"""

    __slots__ = ("b0", "b1", "b2", "a1", "a2", "z1", "z2")

    def __init__(self, coefficients: tuple[float, float, float, float, float]):
        self.b0, self.b1, self.b2, self.a1, self.a2 = coefficients
        self.z1 = 0.0
        self.z2 = 0.0

    def set_coefficients(self, coefficients: tuple[float, float, float, float, float]) -> None:
        self.b0, self.b1, self.b2, self.a1, self.a2 = coefficients

    def reset(self) -> None:
        self.z1 = 0.0
        self.z2 = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        b0, b1, b2, a1, a2 = self.b0, self.b1, self.b2, self.a1, self.a2
        z1, z2 = self.z1, self.z2
        y = np.empty(x.size, dtype=np.float64)
        for i in range(x.size):
            xi = float(x[i])
            yi = b0 * xi + z1
            z1 = b1 * xi - a1 * yi + z2
            z2 = b2 * xi - a2 * yi
            y[i] = yi
        self.z1, self.z2 = z1, z2
        return y


class NoiseCancelProcessor:
    """对单个音频块执行滤波、反相、增益平滑、平衡和限幅。

    这个类不接触声卡，可以直接用 numpy 数组做离线测试。
    """

    def __init__(
        self,
        sample_rate: int,
        *,
        gain: float = DEFAULT_GAIN,
        hp_hz: float = DEFAULT_HP_HZ,
        lp_hz: float = DEFAULT_LP_HZ,
        balance: float = 0.0,
        filters_enabled: bool = True,
    ) -> None:
        self.sample_rate = int(sample_rate)
        if self.sample_rate < 8_000:
            raise ValueError("采样率过低")
        self._gain = float(np.clip(gain, MIN_GAIN, MAX_GAIN))
        self._balance = float(np.clip(balance, -1.0, 1.0))
        self._filters_enabled = bool(filters_enabled)
        self._hp_hz = float(np.clip(hp_hz, 10.0, self.sample_rate * 0.40))
        self._lp_hz = float(np.clip(lp_hz, 100.0, self.sample_rate * 0.45))
        if self._lp_hz <= self._hp_hz * 1.2:
            self._lp_hz = min(self.sample_rate * 0.45, max(self._hp_hz * 2.0, 200.0))
        self._hp = Biquad(_design_highpass(self.sample_rate, self._hp_hz))
        self._lp = Biquad(_design_lowpass(self.sample_rate, self._lp_hz))
        self._run = False
        self._fade = 0.0
        self._gain_s = self._gain
        self._balance_s = self._balance
        self.limiter_active = False
        self.input_peak = 0.0
        self.output_peak = 0.0

    # ---- 参数 ---------------------------------------------------------
    @property
    def gain(self) -> float:
        return self._gain

    @gain.setter
    def gain(self, value: float) -> None:
        self._gain = float(np.clip(float(value), MIN_GAIN, MAX_GAIN))

    @property
    def balance(self) -> float:
        return self._balance

    @balance.setter
    def balance(self, value: float) -> None:
        self._balance = float(np.clip(float(value), -1.0, 1.0))

    @property
    def hp_hz(self) -> float:
        return self._hp_hz

    @property
    def lp_hz(self) -> float:
        return self._lp_hz

    @property
    def filters_enabled(self) -> bool:
        return self._filters_enabled

    def set_filters(self, hp_hz: float | None = None, lp_hz: float | None = None) -> None:
        hp = self._hp_hz if hp_hz is None else float(np.clip(hp_hz, 10.0, self.sample_rate * 0.40))
        lp = self._lp_hz if lp_hz is None else float(np.clip(lp_hz, 100.0, self.sample_rate * 0.45))
        if lp <= hp * 1.2:
            if hp_hz is not None:
                hp = max(10.0, min(hp, lp / 1.25))
            else:
                lp = min(self.sample_rate * 0.45, hp * 1.5)
        if hp != self._hp_hz:
            self._hp_hz = hp
            self._hp.set_coefficients(_design_highpass(self.sample_rate, hp))
        if lp != self._lp_hz:
            self._lp_hz = lp
            self._lp.set_coefficients(_design_lowpass(self.sample_rate, lp))

    def set_filters_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._filters_enabled:
            return
        self._filters_enabled = enabled
        # 绕过/恢复滤波器时清空历史，避免旧状态造成瞬态爆音。
        self._hp.reset()
        self._lp.reset()

    # ---- 运行状态 -----------------------------------------------------
    def begin(self) -> None:
        """开始一次新的输出：淡入并重置历史和参数平滑状态。"""

        self._hp.reset()
        self._lp.reset()
        self._fade = 0.0
        self._gain_s = self._gain
        self._balance_s = self._balance
        self.limiter_active = False
        self._run = True

    def request_stop(self) -> None:
        """请求淡出；音频回调仍需继续运行直到 is_silent() 为真。"""

        self._run = False

    def is_silent(self) -> bool:
        return (not self._run) and self._fade < 1.5e-3

    # ---- 音频处理 -----------------------------------------------------
    def process(self, block: np.ndarray) -> np.ndarray:
        """处理一块单声道输入，返回 float32 的立体声反相输出 (n, 2)。"""

        x = np.asarray(block, dtype=np.float64).reshape(-1)
        n = x.size
        if n == 0:
            return np.zeros((0, 2), dtype=np.float32)

        sample_rate = self.sample_rate
        t = np.arange(1, n + 1, dtype=np.float64) / sample_rate
        target = 1.0 if self._run else 0.0
        fade_curve = target + (self._fade - target) * np.exp(-t / FADE_TAU)
        self._fade = float(fade_curve[-1])
        if self._run and 1.0 - self._fade < 2e-4:
            self._fade = 1.0
        if not self._run and self._fade < 1.5e-3:
            self._fade = 0.0
            fade_curve = np.zeros(n, dtype=np.float64)

        gain_curve = self._gain + (self._gain_s - self._gain) * np.exp(-t / PARAM_TAU)
        self._gain_s = float(gain_curve[-1])
        balance_curve = self._balance + (self._balance_s - self._balance) * np.exp(-t / PARAM_TAU)
        self._balance_s = float(balance_curve[-1])

        self.input_peak = float(np.max(np.abs(x)))
        filtered = x
        if self._filters_enabled:
            filtered = self._hp.process(filtered)
            filtered = self._lp.process(filtered)

        # 关键一步：整体乘以 -1，让输出与输入波形反相 180 度。
        y = -filtered * gain_curve * fade_curve

        # 平衡：0 时左右都是 1.0；右满时左 0 右 1.0，左满时左 1.0 右 0。
        left_gain = 1.0 - np.maximum(balance_curve, 0.0)
        right_gain = 1.0 + np.minimum(balance_curve, 0.0)
        left = y * left_gain
        right = y * right_gain

        peak = float(max(np.max(np.abs(left)), np.max(np.abs(right))))
        if peak > LIMIT_LEVEL:
            self.limiter_active = True
            left = np.clip(left, -LIMIT_LEVEL, LIMIT_LEVEL)
            right = np.clip(right, -LIMIT_LEVEL, LIMIT_LEVEL)
        else:
            self.limiter_active = False

        out = np.empty((n, 2), dtype=np.float32)
        out[:, 0] = left
        out[:, 1] = right
        self.output_peak = float(max(np.max(np.abs(out[:, 0])), np.max(np.abs(out[:, 1]))))
        return out


@dataclass(frozen=True)
class EngineConfig:
    input_device: int
    output_device: int
    sample_rate: int = DEFAULT_SAMPLE_RATE
    block_size: int = DEFAULT_BLOCK_SIZE
    mode: str = MODE_FIXED
    adaptive_step: float = DEFAULT_ADAPTIVE_STEP
    adaptive_length: int = DEFAULT_ADAPTIVE_LENGTH

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"未知降噪模式：{self.mode}")


class AncAudioEngine:
    """管理 PortAudio 全双工音频流和界面读取用的监测数据。"""

    def __init__(
        self,
        config: EngineConfig,
        *,
        gain: float = DEFAULT_GAIN,
        hp_hz: float = DEFAULT_HP_HZ,
        lp_hz: float = DEFAULT_LP_HZ,
        balance: float = 0.0,
        filters_enabled: bool = True,
    ) -> None:
        self.config = config
        self.mode = config.mode
        self._input_channels = 2 if self.mode == MODE_ADAPTIVE_FF else 1
        self.processor: NoiseCancelProcessor | AdaptiveAncProcessor
        if self.mode == MODE_FIXED:
            self.processor = NoiseCancelProcessor(
                config.sample_rate,
                gain=gain,
                hp_hz=hp_hz,
                lp_hz=lp_hz,
                balance=balance,
                filters_enabled=filters_enabled,
            )
        else:
            self.processor = AdaptiveAncProcessor(
                config.sample_rate,
                config.block_size,
                mode=MODE_FEEDFORWARD if self.mode == MODE_ADAPTIVE_FF else MODE_FEEDBACK,
                mu=config.adaptive_step,
                length=config.adaptive_length,
            )
        self._monitor_len = max(2048, int(config.sample_rate * MONITOR_SECONDS))
        self._monitor_in = np.zeros(self._monitor_len, dtype=np.float32)
        self._monitor_out = np.zeros(self._monitor_len, dtype=np.float32)
        self._adaptive_stats: dict[str, Any] = {}
        self._ui_lock = threading.Lock()
        self._stream_lock = threading.RLock()
        self._stream: sd.Stream | None = None
        self._running = False
        self._callback_error: str | None = None
        self._last_status = ""
        self._status_events = 0
        self.input_rms = 0.0
        self.output_rms = 0.0
        self.input_peak = 0.0
        self.output_peak = 0.0
        self.input_clipping = False
        self.limiter_active = False
        self.stream_latency: tuple[float | None, float | None] = (None, None)

    # ---- 状态 ---------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_adaptive(self) -> bool:
        return self.mode in (MODE_ADAPTIVE_FB, MODE_ADAPTIVE_FF)

    @property
    def input_channels(self) -> int:
        return self._input_channels

    @property
    def callback_error(self) -> str | None:
        return self._callback_error

    @property
    def status_events(self) -> int:
        return self._status_events

    @property
    def last_status(self) -> str:
        return self._last_status

    @property
    def monitor_len(self) -> int:
        return self._monitor_len

    def stream_is_active(self) -> bool:
        stream = self._stream
        if stream is None:
            return False
        try:
            return bool(stream.active)
        except Exception:
            return False

    # ---- 参数实时更新（由界面线程调用） -------------------------------
    def set_gain(self, gain: float) -> None:
        if self.mode == MODE_FIXED:
            self.processor.gain = gain  # type: ignore[union-attr]

    def set_balance(self, balance: float) -> None:
        if self.mode == MODE_FIXED:
            self.processor.balance = balance  # type: ignore[union-attr]

    def set_filters(self, hp_hz: float, lp_hz: float) -> None:
        if self.mode == MODE_FIXED:
            self.processor.set_filters(hp_hz=hp_hz, lp_hz=lp_hz)  # type: ignore[union-attr]

    def set_filters_enabled(self, enabled: bool) -> None:
        if self.mode == MODE_FIXED:
            self.processor.set_filters_enabled(enabled)  # type: ignore[union-attr]

    def set_adaptive_step(self, step: float) -> None:
        if self.is_adaptive:
            self.processor.set_mu(step)  # type: ignore[union-attr]

    # ---- 音频回调 -----------------------------------------------------
    def _callback(self, indata: np.ndarray, outdata: np.ndarray, frames: int, _time_info: Any, status: Any) -> None:
        try:
            if status:
                with self._ui_lock:
                    self._status_events += 1
                    self._last_status = str(status)
            if self.is_adaptive:
                if self.mode == MODE_ADAPTIVE_FF:
                    x = indata[:, 1]
                    y = self.processor.process(indata[:, :2])
                else:
                    x = indata[:, 0]
                    y = self.processor.process(x)
            else:
                x = indata[:, 0]
                y = self.processor.process(x)
            outdata[:] = y

            frame_count = min(frames, self._monitor_len)
            adaptive_snapshot = self.processor.snapshot() if self.is_adaptive else None
            with self._ui_lock:
                if frame_count >= self._monitor_len:
                    self._monitor_in[:] = x[-self._monitor_len:]
                    self._monitor_out[:] = y[-self._monitor_len:, 0]
                else:
                    if frame_count:
                        self._monitor_in[:-frame_count] = self._monitor_in[frame_count:]
                        self._monitor_in[-frame_count:] = x[-frame_count:]
                        self._monitor_out[:-frame_count] = self._monitor_out[frame_count:]
                        self._monitor_out[-frame_count:] = y[-frame_count:, 0]
                self.input_peak = float(np.max(np.abs(x))) if x.size else 0.0
                self.output_peak = float(np.max(np.abs(y))) if y.size else 0.0
                self.input_rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
                self.output_rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) if y.size else 0.0
                self.input_clipping = self.input_peak >= 0.999
                self.limiter_active = bool(self.processor.limiter_active)
                if adaptive_snapshot is not None:
                    self._adaptive_stats = adaptive_snapshot
        except Exception as exc:  # 回调中绝不能把异常直接抛给 PortAudio 而不记下来
            outdata.fill(0.0)
            self._callback_error = f"{type(exc).__name__}: {exc}"
            raise sd.CallbackAbort from exc

    # ---- 启动/停止 -----------------------------------------------------
    def start(self) -> None:
        with self._stream_lock:
            if self._running or self._stream is not None:
                return
            self._callback_error = None
            self._last_status = ""
            self._status_events = 0
            with self._ui_lock:
                self._monitor_in.fill(0.0)
                self._monitor_out.fill(0.0)
                self.input_rms = self.output_rms = 0.0
                self.input_peak = self.output_peak = 0.0
                self.input_clipping = self.limiter_active = False
            self.processor.begin()
            with self._ui_lock:
                self._adaptive_stats = self.processor.snapshot() if self.is_adaptive else {}
            stream = None
            try:
                stream = sd.Stream(
                    device=(self.config.input_device, self.config.output_device),
                    samplerate=self.config.sample_rate,
                    blocksize=self.config.block_size,
                    channels=(self._input_channels, 2),
                    dtype=DISPLAY_SAMPLE_FORMAT,
                    latency="low",
                    callback=self._callback,
                )
                stream.start()
            except Exception:
                self.processor.request_stop()
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                raise
            self._stream = stream
            self._running = True
            try:
                latency = stream.latency
                if isinstance(latency, (tuple, list)) and len(latency) >= 2:
                    self.stream_latency = (float(latency[0]), float(latency[1]))
                else:
                    self.stream_latency = (float(latency), float(latency))
            except Exception:
                self.stream_latency = (None, None)

    def stop(self, fade_wait_s: float = 0.35) -> None:
        """先淡出再关闭音频流；约需 0.1 秒，可在界面线程直接调用。"""

        with self._stream_lock:
            stream = self._stream
            if stream is None:
                self._running = False
                return
            self.processor.request_stop()
            deadline = time.monotonic() + max(0.0, fade_wait_s)
            while time.monotonic() < deadline and not self.processor.is_silent():
                time.sleep(0.004)
            try:
                with self._ui_lock:
                    self._monitor_in.fill(0.0)
                    self._monitor_out.fill(0.0)
                    self.input_rms = self.output_rms = 0.0
                    self.input_peak = self.output_peak = 0.0
                    self.input_clipping = self.limiter_active = False
                    self._adaptive_stats = {}
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
            self._stream = None
            self._running = False

    # ---- 界面读取 -----------------------------------------------------
    def get_monitor(self) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """返回 (最近输入, 最近输出左声道, 统计信息) 的安全拷贝。"""

        with self._ui_lock:
            mon_in = self._monitor_in.copy()
            mon_out = self._monitor_out.copy()
            stats = {
                "input_rms": self.input_rms,
                "output_rms": self.output_rms,
                "input_peak": self.input_peak,
                "output_peak": self.output_peak,
                "input_clipping": self.input_clipping,
                "limiter_active": self.limiter_active,
                "status_events": self._status_events,
                "last_status": self._last_status,
                "mode": self.mode,
            }
            stats.update(self._adaptive_stats)
            stats["mode"] = self.mode
        return mon_in, mon_out, stats
