#!/usr/bin/env python3
"""MiMo Voice Clone - Minimal Server (no openai dependency)"""

import os
import io
import base64
import json
import subprocess
import tempfile
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

# Use urllib (built-in) instead of httpx/openai
import urllib.request
import urllib.error


API_BASE = "https://api.xiaomimimo.com/v1"


# Audio format detection
def detect_audio_type(data: bytes) -> str:
    if data[:3] == b"ID3" or data[:2] == b"\xff\xfb" or data[:2] == b"\xff\xf3":
        return "audio/mpeg"
    if data[:4] == b"RIFF":
        return "audio/wav"
    if data[:4] == b"\x00\x00\x00\x18" or data[:4] == b"\x00\x00\x00\x1c" or data[4:8] == b"ftyp":
        return "audio/aac"
    if data[4:8] == b"ftyp" and (data[8:12] in [b"mp4 ", b"M4A ", b"isom"]):
        return "audio/aac"
    if data[:4] == b"OggS":
        return "audio/ogg"
    if data[:4] == b"fLaC":
        return "audio/flac"
    return "audio/wav"


def convert_to_mp3(audio_data: bytes) -> bytes:
    """Convert audio to mp3 using ffmpeg"""
    try:
        with tempfile.NamedTemporaryFile(suffix=".aac", delete=False) as f:
            f.write(audio_data)
            input_path = f.name
        output_path = input_path.replace(".aac", ".mp3")
        subprocess.run(
            ["ffmpeg", "-y", "-i", input_path, "-codec:a", "libmp3lame", "-q:a", "2", output_path],
            capture_output=True, check=True, timeout=30
        )
        with open(output_path, "rb") as f:
            result = f.read()
        os.unlink(input_path)
        os.unlink(output_path)
        return result
    except FileNotFoundError:
        raise Exception("FFmpeg tidak ditemukan. Install: pkg install ffmpeg")
    except subprocess.TimeoutExpired:
        raise Exception("Konversi audio timeout")


def clone_voice(voice_b64: str, text: str, style: str = "") -> bytes:
    api_key = os.environ.get("MIMO_API_KEY")
    if not api_key:
        raise Exception("MIMO_API_KEY belum diset")

    payload = {
        "model": "mimo-v2.5-tts-voiceclone",
        "messages": [
            {"role": "user", "content": style},
            {"role": "assistant", "content": text},
        ],
        "audio": {"format": "wav", "voice": voice_b64},
    }

    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{API_BASE}/chat/completions",
        data=data,
        headers={
            "Content-Type": "application/json",
            "api-key": api_key,
        },
    )

    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.loads(resp.read())

    audio_b64 = result["choices"][0]["message"]["audio"]["data"]
    return base64.b64decode(audio_b64)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory="static", **kwargs)

    def do_POST(self):
        if self.path != "/api/clone":
            self.send_error(404)
            return

        try:
            content_type = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in content_type:
                self.send_json(400, {"error": "Invalid content type"})
                return

            boundary = content_type.split("boundary=")[1].encode()
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            parts = self.parse_multipart(body, boundary)

            text = parts.get("text", b"").decode()
            style = parts.get("style", b"").decode()
            voice_data = parts.get("voice", b"")

            if not text or not voice_data:
                self.send_json(400, {"error": "Teks dan file audio wajib diisi"})
                return

            # Detect mime & convert AAC if needed
            mime = detect_audio_type(voice_data)
            if mime == "audio/aac":
                voice_data = convert_to_mp3(voice_data)
                mime = "audio/mpeg"

            b64 = base64.b64encode(voice_data).decode()
            voice_b64 = f"data:{mime};base64,{b64}"

            audio_bytes = clone_voice(voice_b64, text, style)

            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(audio_bytes)))
            self.end_headers()
            self.wfile.write(audio_bytes)

        except Exception as e:
            self.send_json(500, {"error": str(e)})

    def parse_multipart(self, body: bytes, boundary: bytes) -> dict:
        parts = {}
        chunks = body.split(b"--" + boundary)
        for chunk in chunks[1:-1]:
            if b"\r\n\r\n" not in chunk:
                continue
            header, content = chunk.split(b"\r\n\r\n", 1)
            header_str = header.decode(errors="ignore")
            if 'name="' in header_str:
                name = header_str.split('name="')[1].split('"')[0]
                parts[name] = content.rstrip(b"\r\n")
        return parts

    def send_json(self, code, data):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, format, *args):
        if "/api/" in str(args[0]):
            print(f"[API] {args[0]}")


def main():
    port = int(os.environ.get("PORT", 5000))
    print(f"Server: http://localhost:{port}")
    print("Set: export MIMO_API_KEY='your-key'")
    server = HTTPServer(("0.0.0.0", port), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
