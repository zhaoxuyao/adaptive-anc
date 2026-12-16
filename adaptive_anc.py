"""Adaptive active noise control processor.

The processor estimates the secondary acoustic path (headphones -> microphone)
with a short, low-level white-noise probe, then runs a block FxLMS/FxNLMS
controller.  Two layouts are supported:

feedback ("fb")
    One microphone, used as the error microphone.  The estimated primary
    noise is reconstructed as ``e - S_hat * y``.  The controller output is
    delayed by one block so that the block update stays causal.

feedforward ("ff")
    Two input channels: channel 0 is a reference microphone and channel 1 is
    the error microphone.  ``S_hat * reference`` is used as the filtered
    reference for FxLMS.

No third-party DSP library is used; only NumPy is required.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


MODE_FEEDBACK = "fb"
MODE_FEEDFORWARD = "ff"

# 电脑全双工链路的回环延迟通常在 50–230 ms，步长过大时反馈式 FxLMS
# 会在若干秒后发散。实测 MME 虚拟声卡回环（约 190 ms）下 0.005 可稳定
# 收敛，0.01 会在数秒后失稳，因此默认值和上限都取保守值。
DEFAULT_STEP = 0.005
MIN_STEP = 0.0005
MAX_STEP = 0.03
DEFAULT_LENGTH = 128
MIN_LENGTH = 16
MAX_LENGTH = 512

FADE_TAU_SECONDS = 0.008
LIMIT_LEVEL = 0.95
PROBE_SECONDS = 0.80
PROBE_AMPLITUDE = 0.05
SETTLE_SECONDS = 2.0
SECONDARY_TAPS = 256
# MME/DirectSound loopback through a virtual cable can have 180–230 ms of
# latency (WASAPI is around 100 ms), so the calibration must search far
# enough to find the real secondary-path peak.
MAX_LAG_SECONDS = 0.40
MIN_COUPLING = 0.005
LEAKAGE = 1e-4
MAX_FILTER_NORM = 8.0
ATTENUATION_TAU_SECONDS = 0.25
CALIBRATION_SEED = 20260315

# 发散保护：当误差信号持续明显大于重建出的初级噪声时，停止自适应并静音，
# 避免反馈回路在延迟变化或步长过大时把输出越推越大。
GUARD_WINDOW_SECONDS = 0.30
GUARD_POWER_RATIO = 4.0
GUARD_MIN_ERROR_RMS = 0.02


def _fir_apply(taps: np.ndarray, history: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Causal FIR on a block; returns (output, new history)."""
    n = x.size
    length = taps.size
    while history.size < length - 1:
        history = np.concatenate((np.zeros(length - 1 - history.size), history))
    if history.size:
        full = np.empty(history.size + n, dtype=np.float64)
        full[: history.size] = history
        full[history.size :] = x
    else:
        full = x.astype(np.float64, copy=True)
    y = sliding_window_view(full, length)[:n] @ taps[::-1]
    new_history = full[-(length - 1) :].copy() if length > 1 else np.empty(0)
    return y, new_history


def _reference_matrix(history: np.ndarray, x: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows are [x(t), x(t-1), ...] for the current block."""
    n = x.size
    while history.size < length - 1:
        history = np.concatenate((np.zeros(length - 1 - history.size), history))
    if history.size:
        full = np.empty(history.size + n, dtype=np.float64)
        full[: history.size] = history
        full[history.size :] = x
    else:
        full = x.astype(np.float64, copy=True)
    windows = sliding_window_view(full, length)[:n][:, ::-1].copy()
    new_history = full[-(length - 1) :].copy() if length > 1 else np.empty(0)
    return windows, new_history


class _DelayFir:
    """Delay + FIR used for the secondary-path model ``S_hat``."""

    __slots__ = ("taps", "delay", "hist_len", "_taps_rev", "_hist")

    def __init__(self, taps: np.ndarray, delay: int):
        self.taps = np.asarray(taps, dtype=np.float64).copy()
        self.delay = max(0, int(delay))
        self.hist_len = self.delay + self.taps.size - 1
        self._taps_rev = self.taps[::-1].copy()
        self._hist = np.zeros(self.hist_len, dtype=np.float64)

    def process(self, x: np.ndarray) -> np.ndarray:
        n = x.size
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if self.hist_len:
            full = np.empty(self.hist_len + n, dtype=np.float64)
            full[: self.hist_len] = self._hist
            full[self.hist_len :] = x
        else:
            full = x.astype(np.float64, copy=True)
        y = sliding_window_view(full, self.taps.size)[:n] @ self._taps_rev
        if self.hist_len:
            self._hist = full[-self.hist_len :].copy()
        return y


class AdaptiveAncProcessor:
    """Block FxLMS adaptive noise canceller with on-line path calibration."""

    def __init__(
        self,
        sample_rate: int,
        block_size: int,
        *,
        mode: str = MODE_FEEDBACK,
        mu: float = DEFAULT_STEP,
        length: int = DEFAULT_LENGTH,
        probe_seconds: float = PROBE_SECONDS,
        probe_amplitude: float = PROBE_AMPLITUDE,
        settle_seconds: float = SETTLE_SECONDS,
        max_lag_seconds: float = MAX_LAG_SECONDS,
        secondary_taps: int = SECONDARY_TAPS,
        min_coupling: float = MIN_COUPLING,
        seed: int = CALIBRATION_SEED,
    ):
        if sample_rate < 8000:
            raise ValueError("sample_rate must be at least 8000 Hz")
        if block_size < 16:
            raise ValueError("block_size must be at least 16 samples")
        if mode not in (MODE_FEEDBACK, MODE_FEEDFORWARD):
            raise ValueError("mode must be 'fb' or 'ff'")
        if not MIN_LENGTH <= length <= MAX_LENGTH:
            raise ValueError(f"length must be in [{MIN_LENGTH}, {MAX_LENGTH}]")
        if probe_seconds < 0.20:
            raise ValueError("probe_seconds must be at least 0.20")
        if not 0.0 < probe_amplitude <= 0.5:
            raise ValueError("probe_amplitude must be in (0, 0.5]")
        if settle_seconds < 0.0:
            raise ValueError("settle_seconds must be non-negative")
        if secondary_taps < 8:
            raise ValueError("secondary_taps must be at least 8")

        self.sample_rate = int(sample_rate)
        self.block_size = int(block_size)
        self.mode = mode
        self._mu = float(np.clip(mu, MIN_STEP, MAX_STEP))
        self._length = int(length)
        self._probe_seconds = float(probe_seconds)
        self._probe_amplitude = float(probe_amplitude)
        self._settle_seconds = float(settle_seconds)
        self._max_lag_seconds = float(max_lag_seconds)
        self._secondary_taps = int(secondary_taps)
        self._min_coupling = float(min_coupling)
        self._seed = int(seed)

        self._run = False
        self._fade = 0.0
        self._state = "idle"
        self._calibration_ok: bool | None = None
        self._cal_progress = 0.0
        self._cal_delay_ms = 0.0
        self._cal_peak = 0.0
        self._cal_coupling_db = -120.0
        self._attenuation_db = 0.0
        self._filter_norm = 0.0
        self._step_size = self._mu

        self._W = np.zeros(self._length, dtype=np.float64)
        self._w_hist = np.zeros(self._length - 1, dtype=np.float64)
        self._xf_hist = np.zeros(self._length - 1, dtype=np.float64)
        self._s_x: _DelayFir | None = None
        self._s_y: _DelayFir | None = None
        self._pending_y = np.zeros(self.block_size, dtype=np.float64)
        self._d_pending = np.zeros(self.block_size, dtype=np.float64)
        self._ema_e = -1.0
        self._ema_d = -1.0
        self._last_error_rms = 0.0
        self._last_ref_rms = 0.0
        self._limiter_active = False
        self._unstable_blocks = 0

        self._probe_samples = np.zeros(0, dtype=np.float64)
        self._cal_settle = 0
        self._cal_total = 0
        self._cal_index = 0
        self._cal_p = np.zeros(0, dtype=np.float64)
        self._cal_e = np.zeros(0, dtype=np.float64)
        self._K_lag = 0

    # ------------------------------------------------------------------ API
    @property
    def state(self) -> str:
        return self._state

    @property
    def step_size(self) -> float:
        return self._mu

    @property
    def filter_length(self) -> int:
        return self._length

    @property
    def limiter_active(self) -> bool:
        return self._limiter_active

    def set_mu(self, mu: float) -> None:
        self._mu = float(np.clip(mu, MIN_STEP, MAX_STEP))

    def begin(self) -> None:
        self._reset_control()
        self._run = True
        self._fade = 0.0
        self._state = "calibrating"
        self._calibration_ok = None
        self._cal_progress = 0.0
        self._cal_delay_ms = 0.0
        self._cal_peak = 0.0
        self._cal_coupling_db = -120.0
        self._attenuation_db = 0.0
        self._filter_norm = 0.0
        self._probe_samples, self._cal_total, self._K_lag, self._cal_settle = self._make_probe()
        self._cal_index = 0
        self._cal_p = np.zeros(self._cal_total, dtype=np.float64)
        self._cal_e = np.zeros(self._cal_total, dtype=np.float64)

    def request_stop(self) -> None:
        self._run = False
        if self._state in ("failed", "unstable"):
            self._fade = 0.0

    def is_silent(self) -> bool:
        return (not self._run) and self._fade < 1.5e-3

    def process(self, indata: np.ndarray) -> np.ndarray:
        arr = np.asarray(indata, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError("indata must be one- or two-dimensional")
        n = arr.shape[0]
        if n == 0:
            return np.zeros((0, 2), dtype=np.float32)

        if self.mode == MODE_FEEDFORWARD:
            if arr.shape[1] < 2:
                raise ValueError("feedforward adaptive mode needs two input channels")
            ref = np.ascontiguousarray(arr[:, 0], dtype=np.float64)
            error = np.ascontiguousarray(arr[:, 1], dtype=np.float64)
        else:
            error = np.ascontiguousarray(arr[:, 0], dtype=np.float64)
            ref = None

        self._last_error_rms = float(np.sqrt(np.mean(error * error))) if n else 0.0
        if ref is not None:
            self._last_ref_rms = float(np.sqrt(np.mean(ref * ref))) if n else 0.0
        else:
            self._last_ref_rms = 0.0

        if self._state == "calibrating":
            out = self._process_calibration(error, n)
        elif self._state == "adapting":
            out = self._process_adapting(error, ref, n)
        elif self._state == "failed":
            self._advance_fade(n)
            out = np.zeros(n, dtype=np.float64)
        elif self._state == "unstable":
            self._advance_fade(n)
            out = np.zeros(n, dtype=np.float64)
        else:
            out = np.zeros(n, dtype=np.float64)

        stereo = np.repeat(out[:, None], 2, axis=1)
        return stereo.astype(np.float32)

    def snapshot(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "adaptive_state": self._state,
            "calibration_progress": float(self._cal_progress),
            "calibration_ok": self._calibration_ok,
            "calibration_delay_ms": float(self._cal_delay_ms),
            "calibration_peak": float(self._cal_peak),
            "calibration_coupling_db": float(self._cal_coupling_db),
            "attenuation_db": float(self._attenuation_db),
            "filter_norm": float(self._filter_norm),
            "filter_length": int(self._length),
            "step_size": float(self._mu),
            "reference_rms": float(self._last_ref_rms) if self.mode == MODE_FEEDFORWARD else None,
            "limiter_active": bool(self._limiter_active),
        }

    # ------------------------------------------------------------- internals
    def _reset_control(self) -> None:
        self._W = np.zeros(self._length, dtype=np.float64)
        self._w_hist = np.zeros(self._length - 1, dtype=np.float64)
        self._xf_hist = np.zeros(self._length - 1, dtype=np.float64)
        self._s_x = None
        self._s_y = None
        self._pending_y = np.zeros(self.block_size, dtype=np.float64)
        self._d_pending = np.zeros(self.block_size, dtype=np.float64)
        self._ema_e = -1.0
        self._ema_d = -1.0
        self._limiter_active = False
        self._unstable_blocks = 0

    def _make_probe(self) -> tuple[np.ndarray, int, int, int]:
        sr = self.sample_rate
        block = self.block_size
        n_probe = max(4 * block, int(round(self._probe_seconds * sr / block)) * block)
        tail_need = int(math.ceil((self._max_lag_seconds * sr + self._secondary_taps) / block)) * block
        n_tail = max(block, tail_need)
        # WASAPI/VB-Cable 等共享模式端点启动后，输入/输出相对延迟会在最初
        # 一两秒内发生变化。先输出静音等待通道稳定，再发出校准探测声，
        # 否则次级路径模型会在校准结束不久就失效，反馈式 FxLMS 可能发散。
        n_settle = int(round(self._settle_seconds * sr / block)) * block
        total = n_settle + n_probe + n_tail
        rng = np.random.default_rng(self._seed)
        noise = rng.standard_normal(n_probe)
        noise -= float(np.mean(noise))
        peak = float(np.max(np.abs(noise)))
        if peak > 0.0:
            noise *= self._probe_amplitude / peak
        fade_len = max(1, min(n_probe // 4, int(round(0.01 * sr))))
        ramp = np.linspace(0.0, 1.0, fade_len, endpoint=False)
        noise[:fade_len] *= ramp
        noise[-fade_len:] *= ramp[::-1]
        k_lag = max(self._secondary_taps + 2, int(round(self._max_lag_seconds * sr)))
        k_lag = min(k_lag, total)
        return noise, total, k_lag, n_settle

    def _advance_fade(self, n: int) -> np.ndarray:
        target = 1.0 if self._run else 0.0
        t = np.arange(1, n + 1, dtype=np.float64) / self.sample_rate
        curve = target + (self._fade - target) * np.exp(-t / FADE_TAU_SECONDS)
        self._fade = float(curve[-1])
        if target == 1.0 and self._fade > 0.9995:
            self._fade = 1.0
            curve[curve > 0.9995] = 1.0
        elif target == 0.0 and self._fade < 1.5e-3:
            self._fade = 0.0
        return curve

    def _apply_fade_and_limit(self, raw: np.ndarray, curve: np.ndarray) -> np.ndarray:
        y = raw * curve
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        self._limiter_active = peak > LIMIT_LEVEL
        if self._limiter_active:
            np.clip(y, -LIMIT_LEVEL, LIMIT_LEVEL, out=y)
        return y

    def _process_calibration(self, error: np.ndarray, n: int) -> np.ndarray:
        curve = self._advance_fade(n)
        out = np.zeros(n, dtype=np.float64)
        start = self._cal_index
        if start < self._cal_total:
            take = min(n, self._cal_total - start)
            probe_start = self._cal_settle
            end_probe = probe_start + self._probe_samples.size
            p0 = max(start, probe_start)
            p1 = min(start + take, end_probe)
            if p1 > p0:
                out[p0 - start : p1 - start] = self._probe_samples[p0 - probe_start : p1 - probe_start]
            y = self._apply_fade_and_limit(out, curve)
            self._cal_p[start : start + take] = y[:take]
            self._cal_e[start : start + take] = error[:take]
            out = y
        self._cal_index += n
        self._cal_progress = min(1.0, self._cal_index / max(1, self._cal_total))
        if self._cal_index >= self._cal_total:
            self._finish_calibration()
        return out

    def _finish_calibration(self) -> None:
        self._cal_progress = 1.0
        p = self._cal_p
        e = self._cal_e
        energy = float(np.dot(p, p))
        if energy <= 1e-12 or not np.isfinite(energy):
            self._calibration_failed()
            return
        n = p.size
        nfft = 1 << (2 * n - 1).bit_length()
        corr = np.fft.irfft(np.fft.rfft(e, nfft) * np.conj(np.fft.rfft(p, nfft)), nfft)
        h = corr[: self._K_lag] / energy
        if not np.all(np.isfinite(h)) or h.size < self._secondary_taps:
            self._calibration_failed()
            return
        # 先找到互相关的真实主峰，再以主峰为中心截取次级路径窗口。
        # 不能按窗口总能量选延迟：实测中零延迟附近的噪声/串音能量可能
        # 超过真正的主峰，结果把噪声当成次级路径，FxLMS 会失稳。
        peak_pos = int(np.argmax(np.abs(h)))
        peak = float(abs(h[peak_pos]))
        if not np.isfinite(peak) or peak < self._min_coupling:
            self._cal_peak = peak if np.isfinite(peak) else 0.0
            self._cal_coupling_db = 20.0 * math.log10(max(self._cal_peak, 1e-12))
            self._calibration_failed()
            return
        delay = max(0, peak_pos - self._secondary_taps // 2)
        delay = min(delay, max(0, h.size - self._secondary_taps))
        h_eff = np.zeros(self._secondary_taps, dtype=np.float64)
        available = h[delay : delay + self._secondary_taps]
        h_eff[: available.size] = available
        self._cal_peak = peak
        self._cal_coupling_db = 20.0 * math.log10(max(peak, 1e-12))
        self._cal_delay_ms = peak_pos * 1000.0 / self.sample_rate
        h_eff[np.abs(h_eff) < 0.01 * peak] = 0.0
        self._s_x = _DelayFir(h_eff, delay)
        self._s_y = _DelayFir(h_eff, delay)
        self._calibration_ok = True
        self._state = "adapting"
        self._cal_index = self._cal_total
        self._W.fill(0.0)
        self._w_hist.fill(0.0)
        self._xf_hist.fill(0.0)
        self._pending_y = np.zeros(self.block_size, dtype=np.float64)
        self._d_pending = np.zeros(self.block_size, dtype=np.float64)
        self._ema_e = -1.0
        self._ema_d = -1.0
        self._filter_norm = 0.0
        self._attenuation_db = 0.0
        self._unstable_blocks = 0

    def _calibration_failed(self) -> None:
        self._calibration_ok = False
        self._state = "failed"
        self._cal_progress = 1.0
        self._s_x = None
        self._s_y = None
        self._W.fill(0.0)
        self._filter_norm = 0.0
        self._attenuation_db = 0.0

    def _process_adapting(self, error: np.ndarray, ref: np.ndarray | None, n: int) -> np.ndarray:
        curve = self._advance_fade(n)
        if self._s_x is None or self._s_y is None:
            return np.zeros(n, dtype=np.float64)

        if self.mode == MODE_FEEDFORWARD:
            assert ref is not None
            y_pre, self._w_hist = _fir_apply(self._W, self._w_hist, ref)
            xf = self._s_x.process(ref)
            y_actual = self._apply_fade_and_limit(y_pre, curve)
            sy = self._s_y.process(y_actual)
            d_hat = error - sy
            self._update_filter(xf, error, n)
        else:
            pending = self._pending_y
            if pending.size != n:
                pending = np.zeros(n, dtype=np.float64)
            self._pending_y = np.zeros(n, dtype=np.float64)
            y_actual = self._apply_fade_and_limit(pending, curve)
            sy = self._s_y.process(y_actual)
            d_hat = error - sy
            xf = self._s_x.process(self._d_pending)
            self._update_filter(xf, error, n)
            self._d_pending = d_hat.copy()
            y_pre, self._w_hist = _fir_apply(self._W, self._w_hist, d_hat)
            self._pending_y = y_pre

        self._update_metrics(error, d_hat, n)
        if self._watch_instability(error, d_hat, n):
            self._state = "unstable"
            self._run = False
            self._pending_y.fill(0.0)
            self._last_error_rms = 0.0
            self._last_ref_rms = 0.0
        return y_actual

    def _update_filter(self, xf: np.ndarray, error: np.ndarray, n: int) -> None:
        XF, self._xf_hist = _reference_matrix(self._xf_hist, xf, self._length)
        if not self._run:
            return
        grad = XF.T @ error / max(1, n)
        denom = float(np.mean(np.sum(XF * XF, axis=1))) + 1e-9
        self._W -= self._mu * grad / denom
        self._W *= 1.0 - LEAKAGE
        norm = float(np.linalg.norm(self._W))
        if norm > MAX_FILTER_NORM:
            self._W *= MAX_FILTER_NORM / norm
            norm = MAX_FILTER_NORM
        self._filter_norm = norm

    def _watch_instability(self, error: np.ndarray, d_hat: np.ndarray, n: int) -> bool:
        if n <= 0:
            return False
        pe = float(np.mean(error * error))
        pd = float(np.mean(d_hat * d_hat))
        error_rms = math.sqrt(max(pe, 0.0))
        if error_rms > GUARD_MIN_ERROR_RMS and pe > GUARD_POWER_RATIO * max(pd, 1e-12):
            self._unstable_blocks += 1
        else:
            self._unstable_blocks = 0
        needed = max(1, int(math.ceil(GUARD_WINDOW_SECONDS * self.sample_rate / n)))
        return self._unstable_blocks >= needed

    def _update_metrics(self, error: np.ndarray, d_hat: np.ndarray, n: int) -> None:
        pe = float(np.mean(error * error)) if n else 0.0
        pd = float(np.mean(d_hat * d_hat)) if n else 0.0
        alpha = math.exp(-n / max(1.0, self.sample_rate * ATTENUATION_TAU_SECONDS))
        if self._ema_e < 0.0:
            self._ema_e = pe
            self._ema_d = pd
        else:
            self._ema_e = alpha * self._ema_e + (1.0 - alpha) * pe
            self._ema_d = alpha * self._ema_d + (1.0 - alpha) * pd
        if self._ema_e > 1e-12:
            att = 10.0 * math.log10(max(self._ema_d, 1e-15) / self._ema_e)
        else:
            att = 0.0
        self._attenuation_db = float(np.clip(att, -30.0, 60.0))
