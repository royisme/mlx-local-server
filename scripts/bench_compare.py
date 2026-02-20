#!/usr/bin/env python3
"""对比 Qwen3-TTS 和 VoxCPM-0.5B 的速度和效果"""
from __future__ import annotations

import sys
import time
import wave
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEXT_FILE = ROOT / "test_input.txt"
OUT_DIR = ROOT / "bench_outputs"


def save_wav(audio: np.ndarray, path: Path, sample_rate: int):
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype("int16")
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    path.write_bytes(buf.getvalue())


def to_numpy(audio) -> np.ndarray:
    if hasattr(audio, "to_numpy"):
        return audio.to_numpy().astype(np.float32, copy=False)
    if hasattr(audio, "tolist"):
        return np.array(audio.tolist(), dtype=np.float32)
    return np.array(audio, dtype=np.float32)


def bench_qwen_tts(text: str):
    from mlx_audio.tts.utils import load_model

    model_id = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"
    print(f"\n{'='*60}")
    print(f"模型: Qwen3-TTS (MLX) — {model_id}")

    t0 = time.perf_counter()
    model = load_model(model_id)
    load_time = time.perf_counter() - t0
    print(f"加载耗时: {load_time:.1f}s")

    sample_rate = model.sample_rate
    print(f"采样率: {sample_rate} Hz")

    t1 = time.perf_counter()
    chunks = []
    for item in model.generate(text=text):
        audio = getattr(item, "audio", item)
        chunks.append(to_numpy(audio))
    gen_time = time.perf_counter() - t1

    if not chunks:
        print("[ERROR] 未生成任何音频")
        return None

    audio_all = np.concatenate(chunks)
    duration = len(audio_all) / sample_rate
    rtf = gen_time / duration if duration > 0 else float("inf")

    out_path = OUT_DIR / "qwen3_tts.wav"
    save_wav(audio_all, out_path, sample_rate)

    print(f"生成耗时: {gen_time:.2f}s")
    print(f"音频时长: {duration:.2f}s")
    print(f"RTF: {rtf:.3f}  (<1 = 超实时)")
    print(f"输出: {out_path}")
    return {
        "name": "Qwen3-TTS (MLX)",
        "load_time": load_time,
        "gen_time": gen_time,
        "duration": duration,
        "rtf": rtf,
        "sample_rate": sample_rate,
        "output": str(out_path),
    }


def bench_voxcpm(text: str):
    from voxcpm import VoxCPM

    model_id = "openbmb/VoxCPM-0.5B"
    print(f"\n{'='*60}")
    print(f"模型: VoxCPM-0.5B (PyTorch/MPS) — {model_id}")

    t0 = time.perf_counter()
    model = VoxCPM.from_pretrained(model_id)
    load_time = time.perf_counter() - t0
    print(f"加载耗时: {load_time:.1f}s")

    sample_rate = 16000
    print(f"采样率: {sample_rate} Hz")

    t1 = time.perf_counter()
    wav = model.generate(
        text=text,
        cfg_value=2.0,
        inference_timesteps=10,
        normalize=True,
        denoise=True,
    )
    gen_time = time.perf_counter() - t1

    if wav is None or len(wav) == 0:
        print("[ERROR] 未生成任何音频")
        return None

    audio_all = np.array(wav, dtype=np.float32)
    duration = len(audio_all) / sample_rate
    rtf = gen_time / duration if duration > 0 else float("inf")

    out_path = OUT_DIR / "voxcpm_0.5b.wav"
    save_wav(audio_all, out_path, sample_rate)

    print(f"生成耗时: {gen_time:.2f}s")
    print(f"音频时长: {duration:.2f}s")
    print(f"RTF: {rtf:.3f}  (<1 = 超实时)")
    print(f"输出: {out_path}")
    return {
        "name": "VoxCPM-0.5B (MPS)",
        "load_time": load_time,
        "gen_time": gen_time,
        "duration": duration,
        "rtf": rtf,
        "sample_rate": sample_rate,
        "output": str(out_path),
    }


def main():
    text = TEXT_FILE.read_text(encoding="utf-8").strip()
    print(f"测试文本: {len(text)} 字符")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    # Qwen3-TTS
    r = bench_qwen_tts(text)
    if r:
        results.append(r)

    # VoxCPM-0.5B
    r = bench_voxcpm(text)
    if r:
        results.append(r)

    # 汇总
    print(f"\n{'='*60}")
    print("对比汇总")
    print(f"{'模型':<25} {'加载(s)':<10} {'生成(s)':<10} {'音频(s)':<10} {'RTF':<8} {'采样率'}")
    print("-" * 80)
    for r in results:
        print(
            f"{r['name']:<25} "
            f"{r['load_time']:<10.1f} "
            f"{r['gen_time']:<10.2f} "
            f"{r['duration']:<10.2f} "
            f"{r['rtf']:<8.3f} "
            f"{r['sample_rate']}"
        )

    print(f"\n试听命令:")
    for r in results:
        print(f"  afplay {r['output']}")


if __name__ == "__main__":
    main()
