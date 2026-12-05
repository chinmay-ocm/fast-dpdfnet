"""Command-line interface for fast-dpdfnet (`optimize`, `enhance`, `benchmark`)."""

from __future__ import annotations

import argparse
import os
import platform
import time
import wave
from pathlib import Path
import numpy as np

from .batched_export import export_batched_baseline
from .dsp import make_vorbis_window
from .graph_opt import optimize_t1_onnx
from .hub import resolve_upstream_onnx
from .streamer import FastDPDFNet


def _read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        if sw != 2:
            raise ValueError(f"Only 16-bit PCM WAV is supported by built-in reader (got {sw * 8}-bit).")
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            raw = raw.reshape(-1, ch).mean(axis=1)
    return raw, sr


def _write_wav(path: str | Path, audio: np.ndarray, sr: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16.tobytes())


def _synthetic_noisy_speech_16k(duration_s: float = 8.0) -> np.ndarray:
    """Deterministic harmonic speech-like signal + street noise for zero-data public benchmarks."""
    rng = np.random.default_rng(42)
    n = int(duration_s * 16000)
    t = np.arange(n, dtype=np.float32) / 16000.0
    # Modulated harmonic speech-like bursts + pauses
    env = ((np.sin(2 * np.pi * 0.6 * t) > -0.1).astype(np.float32)) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.2 * t) ** 2)
    f0 = 140.0 + 25.0 * np.sin(2 * np.pi * 1.1 * t)
    phase = 2 * np.pi * np.cumsum(f0) / 16000.0
    voice = sum((1.0 / k) * np.sin(k * phase) for k in range(1, 10))
    voice = (voice / np.max(np.abs(voice))) * 0.45 * env
    noise = rng.normal(0.0, 0.04, size=n).astype(np.float32)
    return np.clip(voice + noise, -0.99, 0.99).astype(np.float32)


def _run_reference_t1_16k(onnx_path: Path, pcm16k: np.ndarray) -> tuple[float, np.ndarray]:
    """Run upstream or drop-in T=1 ONNX frame-by-frame in pure ONNX Runtime (no sherpa-onnx required)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    state_size = int(meta["state_size"])
    erb_init = np.array([float(x) for x in meta["erb_norm_init"].split(",")], dtype=np.float32)
    spec_init = np.array([float(x) for x in meta["spec_norm_init"].split(",")], dtype=np.float32)

    win = make_vorbis_window(320)
    n_frames = len(pcm16k) // 160
    padded = np.pad(pcm16k[: n_frames * 160], (160, 0), mode="constant")

    def run_once() -> np.ndarray:
        state = np.zeros((state_size,), dtype=np.float32)
        state[: len(erb_init)] = erb_init
        state[len(erb_init) : len(erb_init) + len(spec_init)] = spec_init
        ola = np.zeros(((n_frames + 1) * 160,), dtype=np.float32)
        for idx in range(n_frames):
            frame = padded[idx * 160 : idx * 160 + 320] * win
            c = np.fft.rfft(frame, n=320)
            spec = np.stack([c.real.astype(np.float32), c.imag.astype(np.float32)], axis=-1)[None, None, :, :]
            spec_e, state = sess.run(None, {"spec": spec, "state_in": state})
            ce = spec_e[0, 0, :, 0] + 1j * spec_e[0, 0, :, 1]
            td = np.fft.irfft(ce, n=320).astype(np.float32) * win
            ola[idx * 160 : idx * 160 + 320] += td
        return ola[: n_frames * 160]

    # Warmup 20 frames
    _ = run_once()
    times = []
    out = None
    for _ in range(3):
        t0 = time.perf_counter()
        out = run_once()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times)), out


def cmd_optimize(args: argparse.Namespace) -> None:
    src = resolve_upstream_onnx(args.model, cache_dir=args.cache_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = src.stem

    if args.mode in ("all", "t1"):
        p_t1 = optimize_t1_onnx(src, out_dir / f"{stem}_t1_fp32.onnx", quantize_qint8=False)
        print(f"[T=1 FP32]     {p_t1} ({p_t1.stat().st_size / 1048576:.2f} MB)")
        p_t1_q = optimize_t1_onnx(src, out_dir / f"{stem}_t1_qint8.onnx", quantize_qint8=True)
        print(f"[T=1 PC-QInt8] {p_t1_q} ({p_t1_q.stat().st_size / 1048576:.2f} MB)")

    if args.mode in ("all", "bt"):
        p_bt = export_batched_baseline(src, out_dir / f"{stem}_bt_fp32.onnx", pad8_simd=True)
        print(f"[Seq-BT FP32]  {p_bt} ({p_bt.stat().st_size / 1048576:.2f} MB)")
        p_bt_q = export_batched_baseline(
            src, out_dir / f"{stem}_bt_t{args.chunk_frames}_qint8.onnx", pad8_simd=True, fixed_t_qint8=args.chunk_frames
        )
        print(f"[Seq-BT QInt8] {p_bt_q} ({p_bt_q.stat().st_size / 1048576:.2f} MB, chunk={args.chunk_frames * 10}ms)")


def cmd_enhance(args: argparse.Namespace) -> None:
    audio, sr = _read_wav(args.input)
    model_path = Path(args.model)
    if not model_path.is_file():
        src = resolve_upstream_onnx("baseline")
        model_path = src.parent / "dpdfnet_baseline_bt_fp32.onnx"
        if not model_path.is_file():
            print("Exporting optimized Seq-BT model on first run...")
            export_batched_baseline(src, model_path)

    engine = FastDPDFNet(model_path, intra_op_threads=args.threads)
    t0 = time.perf_counter()
    clean = engine.enhance(audio, sample_rate=sr, output_sample_rate=args.output_sr or sr)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    dur = len(audio) / sr
    _write_wav(args.output, clean, args.output_sr or sr)
    print(f"Saved {args.output} | audio={dur:.2f}s | wall={dt_ms:.1f}ms (RTF={dt_ms / 1000.0 / dur:.4f})")


def cmd_benchmark(args: argparse.Namespace) -> None:
    print(f"=== fast-dpdfnet CPU Benchmark | {platform.platform()} ===")
    src = resolve_upstream_onnx(args.model, cache_dir=args.cache_dir)
    work_dir = Path(args.output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.wav:
        audio, sr = _read_wav(args.wav)
        if sr == 8000:
            from .dsp import HalfBand2xResampler
            pcm16k = HalfBand2xResampler(1).upsample_8k_to_16k(audio[None, :])[0]
        elif sr == 16000:
            pcm16k = audio
        else:
            raise ValueError(f"Benchmark WAV must be 8kHz or 16kHz (got {sr}Hz).")
    else:
        pcm16k = _synthetic_noisy_speech_16k(args.duration)

    n_frames = (len(pcm16k) // 1600) * 10
    pcm16k = pcm16k[: n_frames * 160]
    dur = len(pcm16k) / 16000.0
    print(f"Input: {dur:.2f}s @ 16 kHz ({n_frames} frames, single CPU thread)\n")

    t1_fp32 = optimize_t1_onnx(src, work_dir / f"{src.stem}_t1_fp32.onnx", quantize_qint8=False)
    t1_qint8 = optimize_t1_onnx(src, work_dir / f"{src.stem}_t1_qint8.onnx", quantize_qint8=True)
    bt_fp32 = export_batched_baseline(src, work_dir / f"{src.stem}_bt_fp32.onnx", pad8_simd=True)
    bt_qint8 = export_batched_baseline(src, work_dir / f"{src.stem}_bt_t10_qint8.onnx", pad8_simd=True, fixed_t_qint8=10)

    def snr_db(est: np.ndarray, ref: np.ndarray) -> float:
        return float(10.0 * np.log10(np.sum(ref * ref) / (np.sum((est - ref) ** 2) + 1e-12)))

    t_ref, out_ref = _run_reference_t1_16k(src, pcm16k)
    base_rtf = t_ref / 1000.0 / dur
    print(f"{'Configuration':42s} | {'Size':>6s} | {'CPU Saved':>9s} | {'Throughput':>12s} | {'Speedup':>7s} | {'SI-SNR vs Ref':>13s}")
    print("-" * 106)
    print(f"{'Upstream Baseline':42s} | {src.stat().st_size/1048576:4.1f}MB | {'—':>9s} | {1.0/base_rtf:6.1f}x RT   | {'1.0x':>7s} | {'Ref':>13s}")

    for label, p in [
        ("Drop-in ONNX (FP32)", t1_fp32),
        ("Drop-in ONNX (INT8)", t1_qint8),
    ]:
        tm, out_m = _run_reference_t1_16k(p, pcm16k)
        rtf = tm / 1000.0 / dur
        saved = (1.0 - tm / t_ref) * 100.0
        print(f"{label:42s} | {p.stat().st_size/1048576:4.1f}MB | {-saved:7.0f}%  | {1.0/rtf:6.1f}x RT   | {t_ref/tm:6.2f}x | {snr_db(out_m, out_ref):10.1f} dB")

    eng_fp32 = FastDPDFNet(bt_fp32, intra_op_threads=1)
    eng_qint8 = FastDPDFNet(bt_qint8, intra_op_threads=1)

    for label, eng, p, B, T in [
        ("fast-dpdfnet (batch=1, 40ms, FP32)", eng_fp32, bt_fp32, 1, 4),
        ("fast-dpdfnet (batch=1, 100ms, FP32)", eng_fp32, bt_fp32, 1, 10),
        ("fast-dpdfnet (batch=8, 40ms, FP32)", eng_fp32, bt_fp32, 8, 4),
        ("fast-dpdfnet (batch=8, 100ms, FP32)", eng_fp32, bt_fp32, 8, 10),
        ("fast-dpdfnet (batch=8, 100ms, INT8)", eng_qint8, bt_qint8, 8, 10),
    ]:
        n_sub = (n_frames // T) * T
        batch_pcm = np.repeat(pcm16k[: n_sub * 160][None, :], B, axis=0)
        states = [eng.create_stream() for _ in range(B)]
        _ = eng.process_batch(batch_pcm[:, : T * 160], states, sample_rate=16000)

        times = []
        last_out = None
        for _ in range(3):
            states = [eng.create_stream() for _ in range(B)]
            outs = []
            t0 = time.perf_counter()
            for pos in range(0, n_sub, T):
                outs.append(eng.process_batch(batch_pcm[:, pos * 160 : (pos + T) * 160], states, sample_rate=16000))
            times.append(((time.perf_counter() - t0) * 1000.0 / B) * (n_frames / n_sub))
            last_out = np.concatenate(outs, axis=1)[0]

        med = float(np.median(times))
        rtf = med / 1000.0 / dur
        saved = (1.0 - med / t_ref) * 100.0
        par = snr_db(last_out, out_ref[: len(last_out)])
        print(f"{label:42s} | {p.stat().st_size/1048576:4.1f}MB | {-saved:7.0f}%  | {1.0/rtf:6.1f}x RT   | {t_ref/med:6.2f}x | {par:10.1f} dB")


def main() -> None:
    parser = argparse.ArgumentParser(prog="fast-dpdfnet", description="High-throughput CPU optimizer & batch runtime for Ceva-IP/DPDFNet")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_opt = sub.add_parser("optimize", help="Export optimized T=1 and [B, T] ONNX models from an upstream checkpoint")
    p_opt.add_argument("--model", default="baseline", help="Model name (baseline, dpdfnet2, dpdfnet4, ...) or path to .onnx")
    p_opt.add_argument("--mode", choices=["all", "t1", "bt"], default="all")
    p_opt.add_argument("--chunk-frames", type=int, default=10, help="Chunk frames T for fixed-T QInt8 [B, T] export (10 = 100ms)")
    p_opt.add_argument("--output-dir", default="./models")
    p_opt.add_argument("--cache-dir", default=None)
    p_opt.set_defaults(func=cmd_optimize)

    p_enh = sub.add_parser("enhance", help="Denoise a 16-bit PCM WAV file (8 kHz or 16 kHz)")
    p_enh.add_argument("input", help="Input .wav file")
    p_enh.add_argument("output", help="Output .wav file")
    p_enh.add_argument("--model", default="", help="Path to exported seq_bt_v1 .onnx (auto-exports baseline if omitted)")
    p_enh.add_argument("--output-sr", type=int, choices=[8000, 16000], default=None)
    p_enh.add_argument("--threads", type=int, default=1)
    p_enh.set_defaults(func=cmd_enhance)

    p_ben = sub.add_parser("benchmark", help="Run reproducible CPU RTF + multi-stream batching + parity benchmark")
    p_ben.add_argument("--model", default="baseline", help="Upstream baseline .onnx path or 'baseline'")
    p_ben.add_argument("--wav", default="", help="Optional 8kHz/16kHz .wav file (uses synthetic noisy speech if omitted)")
    p_ben.add_argument("--duration", type=float, default=8.0, help="Synthetic audio duration in seconds")
    p_ben.add_argument("--output-dir", default="./artifacts/bench_models")
    p_ben.add_argument("--cache-dir", default=None)
    p_ben.set_defaults(func=cmd_benchmark)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
