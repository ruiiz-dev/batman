# sonar: acoustic ranging with a computer speaker and microphone

[Leer en español](README.es.md)

`sonar` is a proof of concept that sends a near ultrasonic chirp through a speaker and estimates distances to reflecting surfaces from microphone echoes. It is an independent project inspired by *The Dark Knight*, with no affiliation with DC or Warner Bros.

![Hardware A-scan with an object at 0.30 m and a first detected peak at 0.26 m](docs/img/ascan_30.png)

*Hardware recording: with an object at 0.30 m, the first detected peak is at 0.26 m. Peaks at 0.38, 0.46, and 0.52 m are scene clutter that appears in every run. Image labels: “pings promediados” = averaged pings; “con sustracción de fondo” = with background subtraction; “SNR directo” = direct-path SNR; “umbral” = threshold; “zona ciega” = blind zone; “distancia” = distance.*

> **Safety.** Near ultrasound (18–22 kHz) at high volume **bothers dogs and cats** (they can hear it clearly) and can **damage the tweeters** of small speakers, which are not designed for sustained energy in that band. The default digital amplitude is low (`0.1`), and the audio adapter enforces a hard ceiling (`--max-amplitude`, default `0.5`) before playback. Keep the operating system volume moderate too. If pets are nearby, use short sessions or the audible band.

## Try it without hardware

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ruiiz-dev/batman.git
cd batman
uv sync
uv run sonar demo
uv run sonar demo --plot demo.png
```

`demo` uses a fixed seed, `FakeAudioDevice`, and the same simulated scene and processing chain used in the tests. It prints the simulated distance, measured distance, and absolute error. It never opens an audio device or a plot window. `--plot` saves an A-scan to the path you choose.

Example output from `sonar demo`:

```text
Simulation only: no microphone or speaker was used.
Simulated distance: 1.3000 m
Measured distance:  1.3000 m
Absolute error:     0.05 mm
Ideal scene with low noise: real rooms and hardware will be worse.
```

This ideal, low-noise scene gives better results than you should expect in real rooms with real hardware.

## Use with hardware

On Linux, install PortAudio (`sudo apt install libportaudio2`). Start with `uv run sonar devices` and `uv run sonar diagnose`; the latter measures the speaker and microphone response and suggests a usable band. Then point the computer toward a hard, flat surface in a quiet room and run `uv run sonar ping`. For an audible chirp, put global options before the command: `uv run sonar --band audible ping`.

Use the built in microphone and speakers if possible. Disable noise suppression, echo cancellation, automatic gain control, and audio enhancements: these can erase the chirp. On Windows, WASAPI exclusive mode (`--host-api WASAPI --exclusive`) can avoid voice processing. `sonar calibrate` records a background profile while pointing at free space; `ping` can then subtract it. `sonar live` shows an A-scan and waterfall, and `sonar sweep` collects manually angled measurements. Run `uv run sonar --help` and `uv run sonar COMMAND --help` for all options.

## Measurements

The [hardware measurements](https://ruiiz-dev.github.io/batman/) used one laptop and small objects; they are not a statistical accuracy study.

| Object distance | Reported distance | Observation |
| --- | --- | --- |
| 0.30 m | 0.26 m | Repeatable; about −4 cm bias |
| 0.50 m | 0.47 m | Unreliable: matches clutter that does not move with the object |
| 0.80 m | Not detected | No echo near the object distance |

The repository includes [30 cm](docs/img/ascan_30.png), [50 cm](docs/img/ascan_objeto.png), [no object](docs/img/ascan_vacio.png), [empty room](docs/img/ascan_cuarto_vacio.png), and [30 cm versus 80 cm](docs/img/ascan_30_vs_80.png) A-scans, plus [components](docs/img/montaje-componentes.jpeg) and [breadboard](docs/img/montaje-protoboard.jpeg) photos. The 50 cm A-scan shows the unreliable clutter match, not a successful object detection. The **less than 2 cm distance error** reported by the tests comes from **simulated data**. See the [project log](https://estebanjimenezruiz.com/bitacora/rz-001), [3D hardware notes](https://ruiiz-dev.github.io/batman/hardware.html), and [Pico experiments](pico/) for more context.

## How it works

The program emits a train of windowed chirps and records the response on the same audio clock. A zero phase bandpass filter, matched filter, and Hilbert envelope reveal the direct speaker to microphone path and later echoes. Each ping is aligned to the direct path before coherent averaging, which cancels unknown audio system latency. Optional background subtraction removes static coupling; OS-CFAR and an SNR threshold select echoes while rejecting chirp sidelobes. Distance is sound speed times the delay between echo and direct path, divided by two. The default 18–22 kHz bandwidth corresponds to about 4.3 cm range resolution; resolution and estimation accuracy are different quantities.

## Limits

A single microphone estimates distance, not direction; `sweep` depends on manually turning the device. Laptop speakers and microphones vary strongly near 20 kHz, soft or small surfaces return weak echoes, and objects closer than about 15 cm can overlap the direct path. Weak echoes near the direct path (roughly under 0.6 m) can be masked, causing a false distance to be reported unless `sonar calibrate` was run first. Background subtraction assumes a static scene, so recalibrate after moving the device or a substantial temperature change. Hardware measurements depend on room acoustics, device processing, and calibration.

## Tests

```bash
uv run pytest
```

The tests run without audio hardware. They cover the simulation, measurement pipeline, diagnostics, CLI, and plots. See [CONTRIBUTING.md](CONTRIBUTING.md) for issue reporting and [SECURITY.md](SECURITY.md) for private vulnerability reports.

## Contact

Esteban Jimenez Ruiz: [contacto@estebanjimenezruiz.com](mailto:contacto@estebanjimenezruiz.com). For bugs and questions about the code, please open an issue so others can find the answer.

## License

MIT. See [LICENSE](LICENSE).
