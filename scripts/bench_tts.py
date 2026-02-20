#!/usr/bin/env python3
"""
TTS 基准测试脚本

用法：
    python scripts/bench_tts.py                          # 测试默认两个模型
    python scripts/bench_tts.py --text test_input.txt   # 指定文本文件
    python scripts/bench_tts.py --models vibevoice voxcpm  # 指定模型
"""
from __future__ import annotations

import argparse
import sys
import time
import wave
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS = {
    "qwen-tts": "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit",
}

SAMPLE_RATE = 24000  # VibeVoice / Qwen default；VoxCPM 可能不同


def load_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def run_model(model_id: str, text: str, out_path: Path) -> dict:
    from mlx_audio.tts.utils import load_model
    import numpy as np

    print(f"\n{'='*60}")
    print(f"模型: {model_id}")
    print(f"文本: {text[:60]}{'…' if len(text) > 60 else ''}")
    print(f"字数: {len(text)}")

    # 加载
    t0 = time.perf_counter()
    model = load_model(model_id)
    load_time = time.perf_counter() - t0
    print(f"加载耗时: {load_time:.1f}s")

    # 生成
    t1 = time.perf_counter()
    chunks = []
    try:
        for item in model.generate(text=text):
            audio = getattr(item, "audio", item)
            arr = _to_numpy(audio)
            chunks.append(arr)
    except Exception as e:
        print(f"[ERROR] 生成失败: {e}")
        return {"model": model_id, "error": str(e)}
    gen_time = time.perf_counter() - t1

    if not chunks:
        print("[ERROR] 未生成任何音频")
        return {"model": model_id, "error": "no audio output"}

    import numpy as np
    audio_all = np.concatenate(chunks)
    duration_s = len(audio_all) / SAMPLE_RATE
    rtf = gen_time / duration_s if duration_s > 0 else float("inf")

    # 保存 WAV
    _save_wav(audio_all, out_path)

    print(f"生成耗时: {gen_time:.2f}s")
    print(f"音频时长: {duration_s:.2f}s")
    print(f"实时率 RTF: {rtf:.3f}  (越小越快，<1 代表超实时)")
    print(f"输出文件: {out_path}")

    return {
        "model": model_id,
        "load_time": load_time,
        "gen_time": gen_time,
        "duration_s": duration_s,
        "rtf": rtf,
        "output": str(out_path),
    }


def _to_numpy(audio):
    import numpy as np
    if hasattr(audio, "to_numpy"):
        arr = audio.to_numpy()
    elif hasattr(audio, "tolist"):
        arr = np.array(audio.tolist(), dtype=np.float32)
    else:
        arr = np.array(audio, dtype=np.float32)
    return arr.astype(np.float32, copy=False)


def _save_wav(audio, path: Path):
    import numpy as np
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype("int16")
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    path.write_bytes(buf.getvalue())


def main():
    parser = argparse.ArgumentParser(description="TTS 基准测试")
    parser.add_argument("--text", default="test_input.txt", help="输入文本文件路径")
    parser.add_argument(
        "--models", nargs="+", default=["qwen-tts"],
        choices=list(MODELS.keys()),
        help=f"要测试的模型（可选: {', '.join(MODELS.keys())}）",
    )
    parser.add_argument("--outdir", default=".", help="输出目录")
    args = parser.parse_args()

    text_path = ROOT / args.text if not Path(args.text).is_absolute() else Path(args.text)
    if not text_path.exists():
        print(f"[ERROR] 找不到文本文件: {text_path}")
        sys.exit(1)

    text = load_text(text_path)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for name in args.models:
        model_id = MODELS[name]
        out_path = out_dir / f"bench_{name}.wav"
        result = run_model(model_id, text, out_path)
        results.append(result)

    # 汇总
    print(f"\n{'='*60}")
    print("汇总对比")
    print(f"{'模型':<12} {'加载(s)':<10} {'生成(s)':<10} {'时长(s)':<10} {'RTF':<8} 文件")
    for r in results:
        if "error" in r:
            print(f"{r['model']:<12} {'ERROR'}")
        else:
            name = r['model'].split('/')[-1]
            print(
                f"{name:<12} "
                f"{r['load_time']:<10.1f} "
                f"{r['gen_time']:<10.2f} "
                f"{r['duration_s']:<10.2f} "
                f"{r['rtf']:<8.3f} "
                f"{r['output']}"
            )


if __name__ == "__main__":
    main()
