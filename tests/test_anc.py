"""反相降噪引擎的离线单元测试。

运行：
    python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import anc_engine
from anc_engine import (
    AncAudioEngine,
    EngineConfig,
    NoiseCancelProcessor,
    enumerate_audio_devices,
)

FS = 48_000
BLOCK = 128


def sine(freq: float, seconds: float, amplitude: float = 0.2, fs: int = FS) -> np.ndarray:
    t = np.arange(int(fs * seconds), dtype=np.float64) / fs
    return amplitude * np.sin(2.0 * np.pi * freq * t)


def run_blocks(processor: NoiseCancelProcessor, signal: np.ndarray, block: int = BLOCK) -> np.ndarray:
    outputs = [
        processor.process(signal[start : start + block])
        for start in range(0, signal.size, block)
    ]
    return np.concatenate(outputs, axis=0)


def amplitude(signal: np.ndarray) -> float:
    return float(np.sqrt(2.0) * np.sqrt(np.mean(np.square(signal.astype(np.float64)))))


class ProcessorTests(unittest.TestCase):
    def test_output_is_inverted_and_scaled(self) -> None:
        signal = sine(440.0, 1.0, 0.2)
        processor = NoiseCancelProcessor(FS, gain=0.7, filters_enabled=False)
        processor.begin()
        output = run_blocks(processor, signal)
        tail = slice(FS // 2, FS)

        np.testing.assert_allclose(output[tail, 0], -0.7 * signal[tail], atol=5e-5)
        np.testing.assert_allclose(output[tail, 1], output[tail, 0], atol=1e-6)
        self.assertTrue(np.all(output <= 1.0) and np.all(output >= -1.0))

    def test_random_noise_is_inverted_sample_by_sample(self) -> None:
        rng = np.random.default_rng(20261215)
        signal = 0.05 * rng.standard_normal(FS // 2)
        processor = NoiseCancelProcessor(FS, gain=0.4, filters_enabled=False)
        processor.begin()
        output = run_blocks(processor, signal)
        tail = slice(FS // 4, FS // 2)

        expected = -0.4 * signal[tail]
        self.assertLess(float(np.max(np.abs(output[tail, 0] - expected))), 5e-5)
        self.assertLess(float(np.max(np.abs(output[tail, 1] - expected))), 5e-5)

    def test_balance_controls_left_and_right(self) -> None:
        signal = sine(440.0, 0.5, 0.2)

        right_heavy = NoiseCancelProcessor(FS, gain=1.0, balance=0.5, filters_enabled=False)
        right_heavy.begin()
        output = run_blocks(right_heavy, signal)
        left_amp = amplitude(output[FS // 4 :, 0])
        right_amp = amplitude(output[FS // 4 :, 1])
        self.assertAlmostEqual(left_amp, 0.5 * 0.2, delta=2e-3)
        self.assertAlmostEqual(right_amp, 0.2, delta=2e-3)

        left_heavy = NoiseCancelProcessor(FS, gain=1.0, balance=-0.5, filters_enabled=False)
        left_heavy.begin()
        output = run_blocks(left_heavy, signal)
        left_amp = amplitude(output[FS // 4 :, 0])
        right_amp = amplitude(output[FS // 4 :, 1])
        self.assertAlmostEqual(left_amp, 0.2, delta=2e-3)
        self.assertAlmostEqual(right_amp, 0.5 * 0.2, delta=2e-3)

    def test_highpass_removes_dc_offset(self) -> None:
        signal = np.full(FS // 2, 0.3, dtype=np.float64)
        processor = NoiseCancelProcessor(FS, gain=1.0, hp_hz=60.0, filters_enabled=True)
        processor.begin()
        output = run_blocks(processor, signal)
        tail = output[FS // 4 :, 0]
        self.assertLess(float(np.max(np.abs(tail))), 1e-3)

    def test_lowpass_attenuates_high_frequency(self) -> None:
        low = NoiseCancelProcessor(FS, gain=0.5, lp_hz=3000.0, filters_enabled=True)
        low.begin()
        low_output = run_blocks(low, sine(1000.0, 0.5, 0.2))
        high = NoiseCancelProcessor(FS, gain=0.5, lp_hz=3000.0, filters_enabled=True)
        high.begin()
        high_output = run_blocks(high, sine(12000.0, 0.5, 0.2))

        low_amp = amplitude(low_output[FS // 4 :, 0])
        high_amp = amplitude(high_output[FS // 4 :, 0])
        self.assertGreater(low_amp, 0.08)
        self.assertLess(high_amp, 0.15 * low_amp)

    def test_limiter_caps_output(self) -> None:
        processor = NoiseCancelProcessor(FS, gain=1.5, filters_enabled=False)
        processor.begin()
        output = run_blocks(processor, sine(440.0, 0.5, 0.9))
        self.assertLessEqual(float(np.max(np.abs(output))), 0.95 + 1e-6)
        self.assertTrue(processor.limiter_active)
        self.assertAlmostEqual(float(np.max(np.abs(output[FS // 4 :]))), 0.95, delta=1e-4)

    def test_fade_in_and_fade_out(self) -> None:
        processor = NoiseCancelProcessor(FS, gain=1.0, filters_enabled=False)
        signal = sine(440.0, 0.2, 0.5)
        processor.begin()
        first = processor.process(signal[:BLOCK])
        self.assertLess(float(np.max(np.abs(first))), 0.2)
        for start in range(BLOCK, signal.size, BLOCK):
            processor.process(signal[start : start + BLOCK])

        processor.request_stop()
        last = None
        for _ in range(200):
            last = processor.process(signal[:BLOCK])
            if processor.is_silent():
                break
        self.assertTrue(processor.is_silent())
        self.assertIsNotNone(last)
        self.assertLess(float(np.max(np.abs(last))), 1e-4)

    def test_parameter_updates_are_smoothed_towards_new_gain(self) -> None:
        signal = sine(440.0, 0.8, 0.2)
        processor = NoiseCancelProcessor(FS, gain=0.2, filters_enabled=False)
        processor.begin()
        output = run_blocks(processor, signal)
        early = amplitude(output[FS // 4 : FS // 2, 0])
        self.assertAlmostEqual(early, 0.2 * 0.2, delta=2e-3)

        processor.gain = 1.0
        processor.balance = 0.5
        output = run_blocks(processor, signal)
        late = amplitude(output[-FS // 4 :, 0])
        self.assertAlmostEqual(late, 0.5 * 0.2, delta=2e-3)

    def test_parameter_and_filter_clamping(self) -> None:
        processor = NoiseCancelProcessor(FS, gain=5.0, balance=-3.0)
        self.assertEqual(processor.gain, 1.5)
        self.assertEqual(processor.balance, -1.0)
        processor.set_filters(hp_hz=5.0, lp_hz=100_000.0)
        self.assertEqual(processor.hp_hz, 10.0)
        self.assertAlmostEqual(processor.lp_hz, FS * 0.45)
        processor.set_filters(hp_hz=2000.0, lp_hz=500.0)
        self.assertLessEqual(processor.lp_hz, 500.0)
        self.assertLess(processor.hp_hz, processor.lp_hz)


class EnumerationTests(unittest.TestCase):
    def test_enumerate_devices_returns_inputs_and_outputs(self) -> None:
        hostapis, devices = enumerate_audio_devices()
        self.assertIsInstance(hostapis, list)
        self.assertIsInstance(devices, list)
        if not devices:
            self.skipTest("当前环境没有音频设备")
        for device in devices:
            self.assertGreaterEqual(device.index, 0)
            self.assertTrue(device.name)
            self.assertGreaterEqual(device.hostapi, 0)
            self.assertTrue(device.is_input or device.is_output)
        self.assertTrue(any(d.is_input for d in devices))
        self.assertTrue(any(d.is_output for d in devices))


class FakeStream:
    """替代 sounddevice.Stream，用来在不碰声卡的情况下测试引擎管理逻辑。"""

    last: "FakeStream | None" = None
    status: str = ""
    signal_amplitude: float = 0.2
    blocks: int = 1

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.active = False
        self.closed = False
        self.latency = (0.012, 0.018)
        FakeStream.last = self

    def start(self) -> None:
        self.active = True
        blocksize = int(self.kwargs["blocksize"])
        callback = self.kwargs["callback"]
        for block_index in range(self.blocks):
            t = (
                block_index * blocksize + np.arange(blocksize, dtype=np.float64)
            ) / FS
            mono = (self.signal_amplitude * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            indata = mono.reshape(blocksize, 1)
            outdata = np.zeros((blocksize, 2), dtype=np.float32)
            callback(indata, outdata, blocksize, None, self.status)  # type: ignore[operator]
            self.last_input = mono.copy()
            self.last_output = outdata.copy()

    def stop(self) -> None:
        self.active = False

    def close(self) -> None:
        self.closed = True


class EngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._original_stream = anc_engine.sd.Stream
        anc_engine.sd.Stream = FakeStream  # type: ignore[assignment]
        FakeStream.last = None
        FakeStream.status = ""
        FakeStream.signal_amplitude = 0.2
        FakeStream.blocks = 1
        self.config = EngineConfig(input_device=3, output_device=4, sample_rate=FS, block_size=BLOCK)

    def tearDown(self) -> None:
        anc_engine.sd.Stream = self._original_stream  # type: ignore[assignment]

    def test_start_monitor_and_stop(self) -> None:
        FakeStream.blocks = 30
        engine = AncAudioEngine(self.config, gain=0.5, filters_enabled=False)
        engine.start()
        try:
            fake = FakeStream.last
            self.assertIsNotNone(fake)
            assert fake is not None
            self.assertEqual(fake.kwargs["device"], (3, 4))
            self.assertEqual(fake.kwargs["samplerate"], FS)
            self.assertEqual(fake.kwargs["blocksize"], BLOCK)
            self.assertEqual(fake.kwargs["channels"], (1, 2))
            self.assertEqual(fake.kwargs["dtype"], "float32")
            self.assertTrue(callable(fake.kwargs["callback"]))
            self.assertTrue(engine.is_running)
            self.assertTrue(engine.stream_is_active())
            self.assertEqual(engine.stream_latency, (0.012, 0.018))

            mon_in, mon_out, stats = engine.get_monitor()
            self.assertEqual(mon_in.size, engine.monitor_len)
            self.assertEqual(mon_out.size, engine.monitor_len)
            self.assertAlmostEqual(stats["input_rms"], 0.2 / np.sqrt(2.0), delta=2e-3)
            self.assertGreater(stats["output_rms"], 0.0)
            # 经过淡入后，回调输出应与输入反相，并按增益缩放、左右声道一致
            last_input = fake.last_input.astype(np.float64)
            last_left = fake.last_output[:, 0].astype(np.float64)
            last_right = fake.last_output[:, 1].astype(np.float64)
            correlation = float(np.corrcoef(last_input, last_left)[0, 1])
            self.assertLess(correlation, -0.9999)
            scale = -float(np.dot(last_left, last_input) / np.dot(last_input, last_input))
            self.assertAlmostEqual(scale, 0.5, delta=2e-3)
            np.testing.assert_allclose(last_left, last_right, atol=1e-6)
        finally:
            engine.stop(fade_wait_s=0.0)

        fake = FakeStream.last
        assert fake is not None
        self.assertFalse(engine.is_running)
        self.assertFalse(fake.active)
        self.assertTrue(fake.closed)
        _mon_in, _mon_out, stats = engine.get_monitor()
        self.assertEqual(stats["input_rms"], 0.0)
        self.assertEqual(stats["output_rms"], 0.0)

    def test_status_events_are_counted(self) -> None:
        FakeStream.status = "input overflow"
        engine = AncAudioEngine(self.config)
        engine.start()
        try:
            self.assertEqual(engine.status_events, 1)
            self.assertEqual(engine.last_status, "input overflow")
            _mon_in, _mon_out, stats = engine.get_monitor()
            self.assertEqual(stats["status_events"], 1)
            self.assertEqual(stats["last_status"], "input overflow")
        finally:
            engine.stop(fade_wait_s=0.0)

    def test_callback_exception_is_recorded_and_closes_stream(self) -> None:
        engine = AncAudioEngine(self.config)

        def boom(_block: np.ndarray) -> np.ndarray:
            raise RuntimeError("processor exploded")

        engine.processor.process = boom  # type: ignore[method-assign]
        with self.assertRaises(anc_engine.sd.CallbackAbort):
            engine.start()
        fake = FakeStream.last
        assert fake is not None
        self.assertTrue(fake.closed)
        self.assertFalse(engine.is_running)
        self.assertIn("processor exploded", engine.callback_error or "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
