"""Command line interface. Thin layer: parses options, calls the engine, renders output."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Annotated, NoReturn

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from sonar.audio import AudioDevice, FakeAudioDevice, SoundDeviceAudio
from sonar.config import AUDIBLE_BAND, NEAR_ULTRASONIC_BAND, SonarConfig
from sonar.diagnostics import recommend_band
from sonar.engine import Measurement, SonarEngine
from sonar.errors import (
    BandOutOfResponseError,
    ClippingError,
    LowSNRError,
    SonarError,
)
from sonar.processing import BackgroundProfile
from sonar.simulation import Reflector, Scene

DEFAULT_BACKGROUND = Path(".sonar") / "background.npz"
SAFETY_NOTE = (
    "Warning: near ultrasound at high volume bothers pets and can damage tweeters. "
    "Keep the system volume moderate."
)

app = typer.Typer(
    help="Acoustic sonar using a computer speaker and microphone.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)


class Band(str, Enum):
    ultrasonic = "ultrasonic"
    audible = "audible"


def make_device(cfg: SonarConfig) -> AudioDevice:
    """Factory for the real device; tests replace it with a fake."""
    return SoundDeviceAudio(
        cfg.input_device, cfg.output_device, cfg.max_amplitude, cfg.host_api, cfg.exclusive
    )


def _fail(exc: SonarError) -> NoReturn:
    err_console.print(f"[bold red]Error:[/] {exc.message}")
    if exc.hint:
        err_console.print(f"[yellow]How to fix it:[/] {exc.hint}")
    raise typer.Exit(code=2)


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except SonarError as exc:
        _fail(exc)


def _parse_device(value: str | None) -> int | str | None:
    if value is None:
        return None
    return int(value) if value.strip().lstrip("-").isdigit() else value


def _cfg(ctx: typer.Context) -> SonarConfig:
    cfg = ctx.obj
    assert isinstance(cfg, SonarConfig)
    return cfg


@app.callback()
def main(
    ctx: typer.Context,
    band: Annotated[Band | None, typer.Option(help="Band preset: ultrasonic=18–22 kHz, audible=8–16 kHz.")] = None,
    f_start: Annotated[float | None, typer.Option(help="Chirp start frequency (Hz).")] = None,
    f_end: Annotated[float | None, typer.Option(help="Chirp end frequency (Hz).")] = None,
    fs: Annotated[int | None, typer.Option(help="Sample rate (Hz).")] = None,
    chirp_ms: Annotated[float | None, typer.Option(help="Chirp duration (ms).")] = None,
    window: Annotated[str | None, typer.Option(help="Chirp window: tukey | hann.")] = None,
    pings: Annotated[int | None, typer.Option(help="Pings to average coherently.")] = None,
    amplitude: Annotated[float | None, typer.Option(help="Digital amplitude (0–1).")] = None,
    max_amplitude: Annotated[float | None, typer.Option(help="Amplitude safety ceiling.")] = None,
    temperature: Annotated[float | None, typer.Option(help="Air temperature (°C).")] = None,
    sound_speed: Annotated[float | None, typer.Option(help="Override the speed of sound (m/s).")] = None,
    direct_path: Annotated[float | None, typer.Option(help="Speaker–microphone separation (m) for bias correction.")] = None,
    max_range: Annotated[float | None, typer.Option(help="Maximum search distance (m).")] = None,
    min_range: Annotated[float | None, typer.Option(help="Near blind zone (m).")] = None,
    min_snr: Annotated[float | None, typer.Option(help="Minimum echo SNR (dB).")] = None,
    input_dev: Annotated[str | None, typer.Option("--input", help="Microphone: index or part of its name.")] = None,
    output_dev: Annotated[str | None, typer.Option("--output", help="Speaker: index or part of its name.")] = None,
    host_api: Annotated[str | None, typer.Option(help="Search for --input/--output only in this host API (e.g. WASAPI).")] = None,
    exclusive: Annotated[bool, typer.Option(help="Exclusive WASAPI mode: bypass Windows voice processing.")] = False,
    warmup: Annotated[int | None, typer.Option(help="Warm-up pings excluded from averaging.")] = None,
    interval_ms: Annotated[float | None, typer.Option(help="Interval between pings (ms).")] = None,
) -> None:
    preset = {Band.ultrasonic: NEAR_ULTRASONIC_BAND, Band.audible: AUDIBLE_BAND}.get(band) if band else None
    with _errors():
        ctx.obj = SonarConfig().with_overrides(
            f_start=f_start if f_start is not None else (preset[0] if preset else None),
            f_end=f_end if f_end is not None else (preset[1] if preset else None),
            fs=fs,
            chirp_duration=chirp_ms / 1e3 if chirp_ms is not None else None,
            window=window,
            n_pings=pings,
            amplitude=amplitude,
            max_amplitude=max_amplitude,
            temperature_c=temperature,
            speed_of_sound_override=sound_speed,
            direct_path_m=direct_path,
            max_range=max_range,
            min_range=min_range,
            min_snr_db=min_snr,
            input_device=_parse_device(input_dev),
            output_device=_parse_device(output_dev),
            host_api=host_api,
            exclusive=exclusive or None,
            warmup_pings=warmup,
            ping_interval=interval_ms / 1e3 if interval_ms is not None else None,
        )


# ------------------------------------------------------------------ helpers


def _load_background(cfg: SonarConfig, path: Path, explicit: bool, disabled: bool) -> BackgroundProfile | None:
    if disabled:
        return None
    if not path.exists():
        if explicit:
            raise SonarError(f"Background profile {path} does not exist.", "Run `sonar calibrate` first.")
        console.print("[dim]No background profile (run `sonar calibrate` to remove static coupling).[/]")
        return None
    return BackgroundProfile.load(path, cfg)


def _echo_table(m: Measurement) -> Table:
    p = m.profile
    table = Table(title=f"Echoes (c = {p.cfg.speed_of_sound:.1f} m/s, {p.n_averaged} pings, "
                        f"resolution {p.cfg.range_resolution * 100:.1f} cm)")
    table.add_column("#", justify="right")
    table.add_column("distance (m)", justify="right")
    table.add_column("delay (ms)", justify="right")
    table.add_column("SNR (dB)", justify="right")
    for i, e in enumerate(m.echoes, 1):
        table.add_row(str(i), f"{e.distance_m:.3f}", f"{e.delay_s * 1e3:.3f}", f"{e.snr_db:.1f}")
    return table


BackgroundOpt = Annotated[Path | None, typer.Option("--background", help=f"Background profile (default: {DEFAULT_BACKGROUND}).")]
NoBackgroundOpt = Annotated[bool, typer.Option("--no-background", help="Do not subtract the background profile.")]


# ----------------------------------------------------------------- commands


@app.command()
def demo(
    ctx: typer.Context,
    plot: Annotated[Path | None, typer.Option(help="Save the simulated A-scan as a PNG.")] = None,
) -> None:
    """Run a deterministic simulation without microphone or speaker access."""
    cfg = _cfg(ctx)
    distance_m = 1.3
    scene = Scene(reflectors=(Reflector(distance_m, 0.05),), noise_std=1e-3,
                  speed_of_sound=cfg.speed_of_sound)
    with _errors():
        measurement = SonarEngine(
            FakeAudioDevice(scene=scene, seed=0, max_amplitude=cfg.max_amplitude), cfg
        ).measure()
    if not measurement.echoes:
        raise typer.Exit(code=2)
    measured_m = measurement.echoes[0].distance_m
    console.print("[bold]Simulation only[/]: no microphone or speaker was used.")
    console.print(f"Simulated distance: {distance_m:.4f} m")
    console.print(f"Measured distance:  {measured_m:.4f} m")
    console.print(f"Absolute error:     {abs(measured_m - distance_m) * 1e3:.2f} mm")
    console.print("Ideal scene with low noise: real rooms and hardware will be worse.")
    if plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from sonar.viz import profile_figure

        fig = profile_figure(measurement.profile, measurement.echoes)
        fig.savefig(plot, dpi=120)
        plt.close(fig)
        console.print(f"Simulated A-scan saved to {plot}")


@app.command()
def devices(ctx: typer.Context) -> None:
    """List input/output devices and supported sample rates."""
    cfg = _cfg(ctx)
    with _errors():
        infos = make_device(cfg).list_devices()
    table = Table(title="Audio devices")
    for col in ("idx", "name", "host API", "in", "out", "default fs", "supported fs"):
        table.add_column(col)
    for d in infos:
        mark = (" [green](in)[/]" if d.is_default_input else "") + (" [green](out)[/]" if d.is_default_output else "")
        table.add_row(
            str(d.index), d.name + mark, d.hostapi, str(d.max_input_channels), str(d.max_output_channels),
            f"{d.default_samplerate:.0f}", ", ".join(map(str, d.supported_samplerates)) or "—",
        )
    console.print(table)


@app.command()
def diagnose(
    ctx: typer.Context,
    duration: Annotated[float, typer.Option(help="Sweep duration (s).")] = 2.0,
    min_snr: Annotated[float, typer.Option(help="Minimum SNR for a usable frequency (dB).")] = 15.0,
    plot: Annotated[Path | None, typer.Option(help="Save the response plot to this file.")] = None,
) -> None:
    """Sweep frequencies, measure hardware response, and recommend a band."""
    cfg = _cfg(ctx)
    console.print(f"[dim]{SAFETY_NOTE}[/]")
    console.print("Measuring ambient noise, then playing a sweep… please keep quiet.")
    with _errors():
        response = SonarEngine(make_device(cfg), cfg).diagnose(duration=duration)

    table = Table(title="Response by 1 kHz band")
    table.add_column("band (kHz)")
    table.add_column("mean SNR (dB)", justify="right")
    table.add_column("")
    top = int(response.freqs[-1] // 1000)
    for k in range(1, top):
        snr = response.mean_snr(k * 1e3, (k + 1) * 1e3)
        bar = "█" * max(0, min(40, int(snr / 2)))
        color = "green" if snr >= min_snr else "red"
        table.add_row(f"{k}–{k + 1}", f"[{color}]{snr:.1f}[/]", f"[{color}]{bar}[/]")
    console.print(table)

    coverage = response.coverage(cfg.f_start, cfg.f_end, min_snr)
    if coverage < 0.8:
        console.print(
            f"[yellow]The current band {cfg.f_start:.0f}–{cfg.f_end:.0f} Hz is usable over only "
            f"{coverage:.0%} of its range: it is outside the hardware response.[/]"
        )
    recommendation = None
    try:
        recommendation = recommend_band(response, min_snr_db=min_snr)
    except BandOutOfResponseError as exc:
        err_console.print(f"[bold red]{exc.message}[/]\n[yellow]{exc.hint}[/]")
    if recommendation:
        r = recommendation
        console.print(
            f"[bold green]Recommended band:[/] {r.f_start:.0f}–{r.f_end:.0f} Hz ({r.kind}, "
            f"mean SNR {r.mean_snr_db:.0f} dB, resolution {r.range_resolution(cfg.speed_of_sound) * 100:.1f} cm)"
        )
        console.print(f"  Use it with: [cyan]sonar --f-start {r.f_start:.0f} --f-end {r.f_end:.0f} ping[/]")
        if r.kind != "near-ultrasonic":
            console.print("  [yellow]The hardware responds poorly above 17 kHz; the band will be audible.[/]"
                          "  Direct fallback: [cyan]sonar --band audible ping[/]")
    if plot:
        from sonar.viz import frequency_response_figure

        fig = frequency_response_figure(response, min_snr, recommendation, (cfg.f_start, cfg.f_end))
        fig.savefig(plot, dpi=120)
        console.print(f"Plot saved to {plot}")
    if recommendation is None:
        raise typer.Exit(code=2)


@app.command()
def calibrate(
    ctx: typer.Context,
    output: Annotated[Path, typer.Option("--out", help="Where to save the background profile.")] = DEFAULT_BACKGROUND,
) -> None:
    """Record and save background coupling and static reflections."""
    cfg = _cfg(ctx)
    console.print(
        "Calibrating: keep the device in its measurement position, pointing at open space "
        "(with no target in front), and do not move."
    )
    with _errors():
        background = SonarEngine(make_device(cfg), cfg).calibrate()
        background.save(output)
    console.print(f"[green]Background profile saved to {output}[/]")


@app.command()
def ping(
    ctx: typer.Context,
    background: BackgroundOpt = None,
    no_background: NoBackgroundOpt = False,
    plot: Annotated[Path | None, typer.Option(help="Save the A-scan to this file (png/svg/pdf).")] = None,
    show: Annotated[bool, typer.Option(help="Show the A-scan in a window.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="JSON output for scripts.")] = False,
    save_raw: Annotated[Path | None, typer.Option(help="Save the raw recording (.npy) for later analysis.")] = None,
) -> None:
    """Measure once and show the strongest echoes with distance and SNR."""
    cfg = _cfg(ctx)
    with _errors():
        bg = _load_background(cfg, background or DEFAULT_BACKGROUND, background is not None, no_background)
        engine = SonarEngine(make_device(cfg), cfg, bg)
        recording = engine.acquire()
        if save_raw:
            np.save(save_raw, recording)
        m = engine.analyse(recording)

    if as_json:
        payload = {
            "speed_of_sound": cfg.speed_of_sound,
            "direct_snr_db": m.profile.direct_snr_db,
            "pings_averaged": m.profile.n_averaged,
            "echoes": [{"distance_m": e.distance_m, "snr_db": e.snr_db, "delay_s": e.delay_s} for e in m.echoes],
        }
        console.print_json(json.dumps(payload))
    elif m.echoes:
        console.print(_echo_table(m))
    else:
        console.print(
            f"[yellow]No echoes above {cfg.min_snr_db:.0f} dB between {cfg.min_range} and {cfg.max_range} m.[/] "
            "Move closer to a hard, flat surface, increase --pings, or run `sonar calibrate`."
        )
    if plot or show:
        import matplotlib.pyplot as plt

        from sonar.viz import profile_figure

        fig = profile_figure(m.profile, m.echoes)
        if plot:
            fig.savefig(plot, dpi=120)
            console.print(f"A-scan saved to {plot}")
        if show:
            plt.show()


@app.command()
def live(
    ctx: typer.Context,
    background: BackgroundOpt = None,
    no_background: NoBackgroundOpt = False,
    history: Annotated[int, typer.Option(help="Waterfall rows.")] = 120,
) -> None:
    """Show a live echo profile (A-scan + waterfall). Close the window or press Ctrl+C to exit."""
    import matplotlib.pyplot as plt

    from sonar.viz import LiveView

    cfg = _cfg(ctx)
    with _errors():
        bg = _load_background(cfg, background or DEFAULT_BACKGROUND, background is not None, no_background)
        engine = SonarEngine(make_device(cfg), cfg, bg)
        view = LiveView(cfg, history=history)
        try:
            while view.is_open:
                try:
                    m = engine.measure()
                    view.update(m.profile, m.echoes)
                except (LowSNRError, ClippingError) as exc:  # Transient: keep the loop alive.
                    view.show_status(exc.message)
                plt.pause(0.01)
        except KeyboardInterrupt:
            pass
    console.print("Live mode ended.")


@app.command()
def sweep(
    ctx: typer.Context,
    background: BackgroundOpt = None,
    no_background: NoBackgroundOpt = False,
    out: Annotated[Path, typer.Option(help="Polar plot file.")] = Path("sweep.png"),
    show: Annotated[bool, typer.Option(help="Show the plot at the end.")] = False,
) -> None:
    """Turn the device, enter each angle, and measure; then draw a polar radar plot."""
    from sonar.viz import SweepScan, polar_sweep_figure

    cfg = _cfg(ctx)
    scans: list[SweepScan] = []
    with _errors():
        bg = _load_background(cfg, background or DEFAULT_BACKGROUND, background is not None, no_background)
        engine = SonarEngine(make_device(cfg), cfg, bg)
    console.print("Turn the device to the desired angle, enter the angle, and press Enter. Press Enter alone to finish.")
    while True:
        raw = typer.prompt("Angle (°)", default="", show_default=False).strip()
        if not raw:
            break
        try:
            angle = float(raw.replace(",", "."))
        except ValueError:
            err_console.print(f"[red]'{raw}' is not a number.[/]")
            continue
        try:
            m = engine.measure()
        except (LowSNRError, ClippingError) as exc:
            err_console.print(f"[yellow]{exc.message}[/] {exc.hint or ''} Repeat this angle.")
            continue
        except SonarError as exc:
            _fail(exc)
        scans.append(SweepScan(angle, m.profile, tuple(m.echoes)))
        best = f"{m.echoes[0].distance_m:.2f} m ({m.echoes[0].snr_db:.0f} dB)" if m.echoes else "no echoes"
        console.print(f"  {angle:.1f}° → {best}")
    if not scans:
        console.print("No angles were measured.")
        return
    fig = polar_sweep_figure(scans)
    fig.savefig(out, dpi=120)
    console.print(f"[green]Polar plot saved to {out}[/] ({len(scans)} angles)")
    if show:
        import matplotlib.pyplot as plt

        plt.show()
