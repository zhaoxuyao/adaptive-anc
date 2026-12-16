English | [中文](README.zh-CN.md)

# Adaptive ANC Console

A Windows desktop playground for active noise cancellation (ANC). It captures audio from a microphone, runs adaptive filtering, and outputs an anti-phase signal through headphones. The app supports single-microphone feedback and dual-microphone feedforward adaptive ANC, plus a manual fixed-inversion mode.

The application UI is currently in Chinese.

## Modes

- **Adaptive ANC · Single-mic feedback**: the selected input microphone is used as the error microphone. The app continuously cancels residual noise at that microphone position.
- **Adaptive ANC · Dual-mic feedforward**: the input device must provide at least 2 input channels. Channel 1 is the reference microphone and channel 2 is the error microphone. The app calibrates the headphone-to-error-mic secondary path, then drives an adaptive filter from the reference signal.
- **Fixed inversion (manual)**: the original mode. It outputs `−filtered input × gain` without adaptive learning. Useful as a baseline and for basic testing.

Built with Python, Tkinter, sounddevice/PortAudio for full-duplex audio, and NumPy for real-time DSP. SciPy is not required.

## Read this first: performance and safety

- The app uses an adaptive algorithm structure common in commercial ANC headphones, but a PC plus ordinary headphones is not equivalent to a commercial ANC headset. Real products rely on a sealed acoustic cavity, dedicated error-microphone placement, reference-microphone geometry, fixed acoustic/FIR calibration, and extensive measurement-driven tuning. This project does not promise comparable noise reduction in arbitrary environments.
- In single-mic feedback mode, the microphone acts as the error microphone. The cancellation is local to that microphone position and is not guaranteed to match the reduction at the eardrum. Place the microphone near the headphone outlet. Dual-mic feedforward requires two microphone channels at suitable physical locations; the channels of a typical PC microphone array are not necessarily a good reference/error pair.
- In adaptive modes, the headphones first play a low-level white-noise probe for about **0.8 seconds**, after roughly 2 seconds of silence. This measures the headphone-to-error-mic delay and coupling. Lower your system volume first. If you hear howling, harsh noise, pressure, or any discomfort, press `Esc` or click **Stop (Esc)** immediately.
- The signal path includes fade-in/fade-out, a ±0.95 limiter, an adaptive-filter norm cap of 8.0, and divergence protection. If the error grows abnormally for about 0.3 seconds, adaptation stops and the output is muted. This does not guarantee that howling cannot occur with every device or volume setting.
- Use headphones only, and start with a low adaptive speed. The default is 35%. Do not play the output through loudspeakers at high volume.
- The “estimated attenuation” shown in the UI is a model estimate based on the power ratio of the reconstructed primary noise to the error signal. It is not an acoustic measurement at the eardrum, and the two can differ substantially.

## Installation and launch

Requirements: Windows 10/11 and Python 3.10+ (verified on Windows with Python 3.14.4).

```powershell
python -m pip install -r requirements.txt
```

Runtime dependencies are only `numpy` and `sounddevice`; Tkinter ships with the official Windows Python installer.

Launch the app with either:

- Double-click `启动自适应降噪台.bat`, or
- Run `python -X utf8 anc_app.py` from the project directory.

`Pillow` is needed only for UI smoke-test screenshots:

```powershell
python -m pip install pillow
```

## Usage

1. **Choose a host API**: the default is `Windows WASAPI`. Switch to `MME` or `Windows DirectSound` if needed. The input and output must share the same host API, for example `WASAPI: Realtek microphone array → Realtek headphones`.
2. **Choose input and output devices**:
   - Feedback mode: select one microphone as the error microphone and real headphones as the output.
   - Feedforward mode: select an input device with at least 2 capture channels. Channel 1 is treated as the reference and channel 2 as the error signal.
   - Fixed-inversion mode: any microphone and headphone pair works.
3. **Sample rate / block size**: `WASAPI` defaults to `48000 Hz / 128 samples`; `MME/DirectSound` defaults to `44100 Hz / 256 samples`. If a buffer warning appears, use a larger block (256 or 512 samples) or change the host API.
4. **Choose the algorithm** at the top of the “降噪控制” (“Noise Control”) card. The default is **Adaptive ANC · Single-mic feedback**. The control panel below switches automatically: adaptive modes show adaptive speed and filter length; fixed mode shows gain, balance, high/low-pass filters, and filter correction.
5. **Adaptive parameters**: the default speed is **35%** (step size μ ≈ 0.0041). Start at the default or lower. Filter length is selectable as `64 / 128 / 256 taps` and defaults to 128. You cannot switch the algorithm or filter length while running, but the adaptive speed can be adjusted live.
6. Click **Start**. An adaptive mode first enters calibration for about 3 seconds (2 seconds of silence, a 0.8-second probe, plus tail time), then switches to adaptive cancellation. The UI shows error-microphone and anti-phase-output waveforms, the error-microphone spectrum, level meters, and the estimated attenuation.
7. Press `Esc`, click the stop button, or close the window to stop. The output fades out briefly on shutdown.

### Audio interface selection with a virtual cable

When using VB-Audio Virtual Cable for loopback self-tests on this machine, the WASAPI software-loopback delay drifted between calibration and runtime (tens to hundreds of samples), which could destabilize single-mic feedback. In the same setup, `MME` had higher latency but was more stable.

- **For adaptive feedback validation over VB-Cable, prefer `MME` with `CABLE Output → CABLE Input`.**
- On real headphones and audio hardware, try `WASAPI` first. If the adaptive guard trips or howling persists, switch to `MME`, lower the adaptive speed, or use fixed inversion.

### Status messages in the UI

| Message | Meaning |
| --- | --- |
| 未检测到麦克风信号 | Input RMS stayed below −100 dBFS for about 1.5 seconds. Check Windows microphone privacy permissions, system input volume and mute controls, and the selected device. |
| 自适应发散保护已触发 | Error RMS exceeded 0.02 and error power exceeded 4× the reconstructed primary-noise power for about 0.3 seconds. Adaptation stopped and the output is muted. Lower the speed, check microphone/headphone placement, or use a more stable host API. |
| 校准失败：误差麦克风没有收到足够的探测声 | The calibration probe did not reach the error microphone strongly enough. Confirm the output device, system volume, and microphone mute state; move the microphone closer to the headphone outlet. |
| 双麦前馈需要输入设备至少 2 个声道 | Select a 2-channel input device/host API, or use single-mic feedback. |
| 音频缓冲报警 | Increase the buffer block size or change the host API. |
| 麦克风与耳机不在同一个音频接口 | Select input and output under the same host API. |

## Screenshots

![Adaptive ANC running](ui_adaptive_running.png)

*Single-mic feedback over MME + VB-Cable with a 220 Hz test tone. Calibration is complete and the estimated attenuation is about +25.3 dB. Cyan is the error microphone; orange is the anti-phase output. This is a virtual-cable algorithm/path validation, not a measurement of real-ear acoustic performance.*

![Fixed inversion running](ui_running.png)

*Fixed-inversion mode over the virtual loopback: output is inverted relative to input; the input/output correlation is −1.00.*

![Idle UI](ui_initial.png)

*Idle UI at launch (single-mic feedback is selected by default).*

## Implementation notes

- `adaptive_anc.py`
  - `AdaptiveAncProcessor` is the adaptive core, implemented entirely in NumPy. After 2 seconds of silence it plays a 0.8-second white-noise probe and detects the bulk secondary-path delay by cross-correlating the probe with the error signal. It captures a 256-tap secondary-path model and enters the `failed` state if the coupling peak is below 0.005. The maximum detectable delay is 0.4 seconds.
  - Single-mic feedback reconstructs the primary noise as `d_hat = error − S_hat × y`. The feedback filter output is delayed by one block to break the algebraic loop. FxNLMS updates the weights using `S_hat × d_hat` as the filtered reference.
  - Dual-mic feedforward uses the reference channel `ref` as input and `S_hat × ref` as the filtered reference; the error channel updates the weights.
  - The adaptive step size is mapped from the UI speed percentage: `MIN_STEP + (MAX_STEP − MIN_STEP) × (pct/100)²`, with `MIN_STEP=0.0005` and `MAX_STEP=0.03`. The default 35% gives μ ≈ 0.00411.
  - Divergence protection stops adaptation and mutes the output after error RMS > 0.02 and error power > 4× the reconstructed primary power persist for about 0.3 seconds. There are also a weight-norm cap of 8.0, leakage 1e-4, and a ±0.95 limiter.
- `anc_engine.py`: device enumeration, the fixed-inversion `NoiseCancelProcessor` (filtering, smoothing, limiting), integration of `AdaptiveAncProcessor`, and the full-duplex `AncAudioEngine`. Adaptive modes select the input channel count automatically (2 for feedforward, 1 otherwise).
- `anc_app.py`: dark-themed Tkinter UI with algorithm switching, device/sample-rate/block selection, adaptive speed and filter length, live waveforms/spectrum/meters/calibration/estimated attenuation, status messages, and safe shutdown.
- Defaults: adaptive speed 35%, filter length 128 taps, fixed-mode gain 70%, high-pass 30 Hz, low-pass 8 kHz; sample rates 44100/48000 Hz; block sizes 64/128/256/512 samples.

### Validation status

- **18 unit tests pass**: `python -X utf8 -m unittest discover -s tests -t . -v`. There are 13 original tests (fixed DSP, device enumeration, fake-audio-stream engine) and 5 new tests (feedback/feedforward offline convergence, calibration failure, divergence protection, parameter clamping, and feedforward channel validation).
- **Offline numerical simulation**: feedback and dual-mic feedforward both converge and noticeably reduce the error signal on a synthetic secondary path with a fixed delay. These are numerical simulations, not acoustic measurements.
- **VB-Cable loopback smoke tests pass**:
  - Fixed inversion: input/output correlation −1.00; output RMS / input RMS ≈ 0.4 at 40% gain.
  - Single-mic feedback (MME, 44100 Hz/128, 220 Hz single tone): calibration delay about 188.9 ms; after 14 seconds the error-microphone RMS was about 0.00256, with a model-estimated attenuation of about +25.3 dB. Shutdown state was normal.
  - A direct engine test (MME, default 35% speed, 22 seconds) reduced error-microphone RMS from about 0.0212 to 0.0012 (about 24.9 dB actual RMS reduction). This is a single-tone virtual-loopback result and cannot be extrapolated to broadband noise or real acoustic performance.
  - Single-mic feedback with WASAPI + VB-Cable became unstable over long runs because of loopback-delay drift; the divergence guard trips. See the interface guidance above.
- **Dual-mic feedforward**: checked with offline simulation and a “two-channel WASAPI routing + UI calibration/start” flow; **not validated acoustically with real dual microphones**.
- **Real microphone/headphones**: the Realtek microphone array and Realtek headphones on this machine could open a full-duplex stream. The fixed mode previously confirmed the real input path at 0% output gain. **No real wearing/ear-canal acoustic measurements were made**; adaptive performance on real headphones needs to be verified in the actual setup.

## Test commands

```powershell
# Unit tests (no audio device required)
python -X utf8 -m unittest discover -s tests -t . -v

# Fixed-inversion loopback smoke test (VB-Cable, WASAPI; overwrites ui_running.png)
python -X utf8 tests/smoke_loopback.py

# Adaptive single-mic feedback loopback test (VB-Cable, MME, ~15 seconds; overwrites ui_adaptive_running.png)
python -X utf8 tests/smoke_adaptive.py
```

The smoke tests occupy the virtual-cable devices. Make sure no other application holds `CABLE Input/Output` exclusively before running them. Audio from the tests goes only through the virtual cable and does not play through real headphones.

## Repository layout

| File | Description |
| --- | --- |
| `adaptive_anc.py` | Adaptive ANC core (calibration, FxNLMS, divergence protection) |
| `anc_engine.py` | Audio engine, device enumeration, fixed DSP, and adaptive processor integration |
| `anc_app.py` | Tkinter GUI |
| `启动自适应降噪台.bat` | Windows double-click launcher |
| `requirements.txt` | Runtime dependencies |
| `tests/test_anc.py` | Original fixed-mode and engine tests |
| `tests/test_adaptive_anc.py` | Adaptive-mode unit tests |
| `tests/smoke_loopback.py` | Fixed-mode VB-Cable loopback test |
| `tests/smoke_adaptive.py` | Adaptive feedback VB-Cable loopback test |
| `ui_initial.png` | Idle UI screenshot |
| `ui_adaptive_running.png` | Adaptive single-mic feedback screenshot |
| `ui_running.png` | Fixed-inversion screenshot |
| `README.zh-CN.md` | Chinese README |
