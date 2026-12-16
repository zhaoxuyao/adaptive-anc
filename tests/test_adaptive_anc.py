"""Offline tests for the adaptive FxLMS/FxNLMS processor."""

from __future__ import annotations

import unittest

import numpy as np

from adaptive_anc import (
    MAX_STEP,
    MIN_STEP,
    MODE_FEEDBACK,
    MODE_FEEDFORWARD,
    AdaptiveAncProcessor,
)


class _Plant:
    """Causal delayed FIR standing in for the headphone->microphone path."""

    def __init__(self, delay: int, taps: list[float]):
        self.h = np.concatenate((np.zeros(delay), np.asarray(taps, dtype=np.float64)))
        self.buf = np.zeros(self.h.size - 1, dtype=np.float64)

    def response(self, n: int) -> np.ndarray:
        full = np.concatenate((self.buf, np.zeros(n, dtype=np.float64)))
        view = np.lib.stride_tricks.sliding_window_view(full, self.h.size)[:n]
        return view @ self.h[::-1]

    def feed(self, y: np.ndarray) -> None:
        self.buf = np.concatenate((self.buf, y))[-(self.h.size - 1) :]


def _simulate(
    *,
    mode: str,
    plant_delay: int,
    plant_taps: list[float],
    length: int,
    mu: float,
    primary_delay: int = 0,
    seconds: float = 4.0,
    probe_seconds: float = 0.25,
    max_lag: float = 0.06,
    bounce_at: int | None = None,
) -> tuple[AdaptiveAncProcessor, float, float, float]:
    sr, block = 8000, 64
    processor = AdaptiveAncProcessor(
        sr,
        block,
        mode=mode,
        mu=mu,
        length=length,
        probe_seconds=probe_seconds,
        settle_seconds=0.0,
        max_lag_seconds=max_lag,
        secondary_taps=16,
        seed=12345,
    )
    processor.begin()
    plant = _Plant(plant_delay, plant_taps)
    total_blocks = int((probe_seconds + 0.15 + seconds) * sr) // block + 20
    err_tail: list[np.ndarray] = []
    pri_tail: list[np.ndarray] = []
    tail_blocks = max(1, int(1.0 * sr) // block)
    bounced = False
    for k in range(total_blocks):
        t = (k * block + np.arange(block)) / sr
        response = plant.response(block)
        if processor.state == "calibrating":
            primary = np.zeros(block, dtype=np.float64)
        else:
            primary = 0.03 * np.sin(2.0 * np.pi * 220.0 * (t - primary_delay / sr))
        error = primary + response
        if bounce_at is not None and not bounced and processor.state == "adapting":
            processor._W[:] = 0.2
            bounced = True
        if mode == MODE_FEEDFORWARD:
            ref = 0.03 * np.sin(2.0 * np.pi * 220.0 * t)
            indata = np.column_stack((ref, error))
        else:
            indata = error
        out = processor.process(indata)[:, 0].astype(np.float64)
        plant.feed(out)
        if processor.state == "adapting":
            err_tail.append(error.copy())
            pri_tail.append(primary.copy())
    e = np.concatenate(err_tail[-tail_blocks:]) if err_tail else np.zeros(1)
    p = np.concatenate(pri_tail[-tail_blocks:]) if pri_tail else np.zeros(1)
    error_rms = float(np.sqrt(np.mean(e * e)))
    primary_rms = float(np.sqrt(np.mean(p * p)))
    attenuation = 20.0 * np.log10(primary_rms / max(error_rms, 1e-12))
    return processor, error_rms, primary_rms, attenuation


class AdaptiveProcessorTests(unittest.TestCase):
    def test_feedback_learns_path_and_cancels_tone(self) -> None:
        processor, _, primary_rms, attenuation = _simulate(
            mode=MODE_FEEDBACK,
            plant_delay=256,
            plant_taps=[0.9, 0.1],
            length=64,
            mu=0.01,
        )
        snap = processor.snapshot()
        self.assertEqual(processor.state, "adapting")
        self.assertIs(snap["calibration_ok"], True)
        self.assertAlmostEqual(snap["calibration_delay_ms"], 32.0, delta=1.0)
        self.assertGreater(primary_rms, 0.02)
        self.assertGreater(attenuation, 10.0)
        self.assertGreater(snap["attenuation_db"], 10.0)

    def test_feedforward_learns_path_and_cancels_tone(self) -> None:
        processor, _, primary_rms, attenuation = _simulate(
            mode=MODE_FEEDFORWARD,
            plant_delay=128,
            plant_taps=[0.9],
            length=256,
            mu=0.02,
            primary_delay=320,
        )
        snap = processor.snapshot()
        self.assertEqual(processor.state, "adapting")
        self.assertIs(snap["calibration_ok"], True)
        self.assertAlmostEqual(snap["calibration_delay_ms"], 16.0, delta=1.0)
        self.assertGreater(primary_rms, 0.02)
        self.assertGreater(attenuation, 15.0)

    def test_calibration_fails_when_probe_is_not_heard(self) -> None:
        processor = AdaptiveAncProcessor(
            8000,
            64,
            mode=MODE_FEEDBACK,
            mu=0.01,
            length=32,
            probe_seconds=0.25,
            settle_seconds=0.0,
            max_lag_seconds=0.02,
            secondary_taps=8,
        )
        processor.begin()
        for _ in range(100):
            processor.process(np.zeros(64))
        self.assertEqual(processor.state, "failed")
        self.assertIs(processor.snapshot()["calibration_ok"], False)
        out = processor.process(np.ones(64))
        np.testing.assert_allclose(out, 0.0)

    def test_instability_guard_mutes_controller(self) -> None:
        processor, _, _, _ = _simulate(
            mode=MODE_FEEDBACK,
            plant_delay=384,
            plant_taps=[0.9, 0.1],
            length=64,
            mu=0.005,
            max_lag=0.10,
            seconds=6.0,
            bounce_at=0,
        )
        self.assertEqual(processor.state, "unstable")
        out = processor.process(np.ones((64, 1)))
        np.testing.assert_allclose(out, 0.0)

    def test_step_and_length_clamping(self) -> None:
        processor = AdaptiveAncProcessor(8000, 64, mode=MODE_FEEDBACK, mu=0.005, length=64, settle_seconds=0.0)
        processor.set_mu(100.0)
        self.assertEqual(processor.step_size, MAX_STEP)
        processor.set_mu(0.0)
        self.assertEqual(processor.step_size, MIN_STEP)
        processor.set_mu(0.01)
        self.assertAlmostEqual(processor.step_size, 0.01)
        with self.assertRaises(ValueError):
            AdaptiveAncProcessor(8000, 64, mode=MODE_FEEDFORWARD, length=64).process(np.zeros(64))


if __name__ == "__main__":
    unittest.main()
