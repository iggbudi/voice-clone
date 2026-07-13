#!/usr/bin/env python3
"""MiMo Voice Clone - Aplikasi voice cloning menggunakan MiMo-V2.5-TTS"""

import os
import sys
import base64
import argparse
from pathlib import Path

try:
    from openai import OpenAI
    import soundfile as sf
    import numpy as np
except ImportError:
    print("Install dependency: pip install openai soundfile numpy")
    sys.exit(1)


def get_client():
    api_key = os.environ.get("MIMO_API_KEY")
    if not api_key:
        print("Error: Set MIMO_API_KEY environment variable")
        print("  export MIMO_API_KEY='your-api-key'")
        sys.exit(1)
    return OpenAI(api_key=api_key, base_url="https://api.xiaomimimo.com/v1")


def encode_audio(audio_path: str) -> str:
    """Encode audio file ke Base64 dengan prefix MIME"""
    path = Path(audio_path)
    if not path.exists():
        print(f"Error: File tidak ditemukan: {audio_path}")
        sys.exit(1)

    ext = path.suffix.lower()
    mime_map = {".mp3": "audio/mpeg", ".wav": "audio/wav"}
    mime = mime_map.get(ext)
    if not mime:
        print(f"Error: Format tidak didukung. Gunakan: {list(mime_map.keys())}")
        sys.exit(1)

    with open(path, "rb") as f:
        audio_bytes = f.read()

    if len(audio_bytes) > 10 * 1024 * 1024:  # 10MB limit
        print("Error: File audio melebihi 10MB")
        sys.exit(1)

    b64 = base64.b64encode(audio_bytes).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def clone_voice(
    client: OpenAI,
    voice_sample: str,
    text: str,
    output: str,
    style: str = "",
    stream: bool = False,
):
    """Clone suara dan generate speech"""
    voice_b64 = encode_audio(voice_sample)
    messages = [
        {"role": "user", "content": style},
        {"role": "assistant", "content": text},
    ]

    if stream:
        clone_streaming(client, messages, voice_b64, output)
    else:
        clone_non_streaming(client, messages, voice_b64, output)


def clone_non_streaming(client, messages, voice_b64, output):
    """Non-streaming voice clone"""
    completion = client.chat.completions.create(
        model="mimo-v2.5-tts-voiceclone",
        messages=messages,
        audio={"format": "wav", "voice": voice_b64},
    )
    message = completion.choices[0].message
    audio_bytes = base64.b64decode(message.audio.data)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "wb") as f:
        f.write(audio_bytes)
    print(f"✓ Audio tersimpan: {output}")


def clone_streaming(client, messages, voice_b64, output):
    """Streaming voice clone"""
    completion = client.chat.completions.create(
        model="mimo-v2.5-tts-voiceclone",
        messages=messages,
        audio={"format": "pcm16", "voice": voice_b64},
        stream=True,
    )
    collected = np.array([], dtype=np.float32)
    for chunk in completion:
        if not chunk.choices:
            continue
        audio = getattr(chunk.choices[0].delta, "audio", None)
        if audio:
            pcm = np.frombuffer(
                base64.b64decode(audio["data"]), dtype=np.int16
            ).astype(np.float32) / 32768.0
            collected = np.concatenate((collected, pcm))

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, collected, samplerate=24000)
    print(f"✓ Audio tersimpan: {output}")


def interactive_mode(client):
    """Mode interaktif"""
    print("═══════════════════════════════════════")
    print("  MiMo Voice Clone - Mode Interaktif")
    print("═══════════════════════════════════════\n")

    voice_path = input("Path audio sample [voice.mp3]: ").strip() or "voice.mp3"
    if not Path(voice_path).exists():
        print(f"Error: {voice_path} tidak ditemukan")
        return

    while True:
        print()
        text = input("Teks (q untuk keluar): ").strip()
        if text.lower() == "q":
            break
        if not text:
            continue

        style = input("Style (opsional, Enter untuk skip): ").strip()
        output = input("Output filename [output.wav]: ").strip() or "output.wav"
        stream = input("Streaming? (y/n) [n]: ").strip().lower() == "y"

        print("Generating...")
        clone_voice(client, voice_path, text, output, style, stream)


def main():
    parser = argparse.ArgumentParser(
        description="MiMo Voice Clone - Clone suara dan generate speech",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh penggunaan:
  # Mode CLI
  python voiceclone.py -v sample.mp3 -t "Halo dunia" -o output.wav

  # Dengan style
  python voiceclone.py -v sample.mp3 -t "Halo" -s "Gaya bicara santai" -o output.wav

  # Streaming mode
  python voiceclone.py -v sample.mp3 -t "Halo" -o output.wav --stream

  # Mode interaktif
  python voiceclone.py -i
        """,
    )
    parser.add_argument("-v", "--voice", help="Path audio sample (mp3/wav)")
    parser.add_argument("-t", "--text", help="Teks yang akan diucapkan")
    parser.add_argument("-s", "--style", default="", help="Gaya bicara (opsional)")
    parser.add_argument("-o", "--output", default="output.wav", help="File output")
    parser.add_argument("--stream", action="store_true", help="Gunakan streaming")
    parser.add_argument("-i", "--interactive", action="store_true", help="Mode interaktif")

    args = parser.parse_args()
    client = get_client()

    if args.interactive:
        interactive_mode(client)
    elif args.voice and args.text:
        clone_voice(client, args.voice, args.text, args.output, args.style, args.stream)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
