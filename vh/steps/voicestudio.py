"""VoiceStudio TTS — local, cloneable voices over an OpenAI-compatible API.

Drop-in replacements for the two TTS entry points this toolkit already has:

    news.edge_tts_speak(text, out_wav, voice=...)   ->  voicestudio.speak(text, out_wav, ...)
    dub.tts_segments(texts, workdir, voice=...)     ->  voicestudio.tts_segments(texts, workdir, ...)

Why it exists. edge_tts is a cloud service and its Korean voice is whichever
preset Microsoft ships; kokoro is local but **has no Korean at all**, which is
why the news pipeline went to edge_tts in the first place. VoiceStudio runs
locally and clones a voice from a 5-15 s reference clip, so a series can keep
one narrator across every episode instead of whatever the preset sounds like.

Measured on an RTX 4090 through an ssh tunnel (2026-09-27): a 5.8 s Korean clip
in 1.0-1.5 s wall, i.e. 4-5x faster than realtime. The FIRST two calls after a
server start are much slower (25 s, then 30 s) — one downloads the AudioSeal
watermark checkpoint, the next pays torch.compile. That is a warm-up cost per
server process, not per call; `warmup()` gets it out of the way.

**The output carries an inaudible AudioSeal watermark** marking it as
synthetic. For our news/science shorts that is aligned with the on-screen AI
disclosure, but it is a property of the audio, so know it is there.

Configuration — never hardcode an address (same rule as VH_RENDER_HOST):

    export VS_BASE_URL="http://127.0.0.1:13900"   # where this machine reaches it
    export VS_SSH_HOST="<render-host>"            # optional: open the tunnel for me
    export VS_REMOTE_PORT="3900"                  # port the backend listens on there

The backend binds loopback only unless OMNIVOICE_API_KEY is set, so the tunnel
is how a remote caller reaches it — no port is opened on the host. With
VS_SSH_HOST set, `ensure_tunnel()` opens `VS_BASE_URL`'s port to that host's
VS_REMOTE_PORT and leaves it up for the session.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from .. import config

BASE_URL = os.environ.get("VS_BASE_URL", "http://127.0.0.1:13900").rstrip("/")
SSH_HOST = os.environ.get("VS_SSH_HOST")          # unset -> assume already reachable
SSH_PORT = os.environ.get("VS_SSH_PORT")          # optional ssh port
REMOTE_PORT = os.environ.get("VS_REMOTE_PORT", "3900")
API_KEY = os.environ.get("VS_API_KEY")            # only if the host set OMNIVOICE_API_KEY

# "alloy" is an OpenAI alias that maps to the active engine's default voice.
# Pass a voice-profile id here instead to speak in a cloned voice.
DEFAULT_VOICE = os.environ.get("VS_VOICE", "alloy")
DEFAULT_MODEL = os.environ.get("VS_MODEL", "tts-1")


def _req(path: str, payload: dict | None = None, timeout: int = 180,
         raw: bool = False) -> bytes:
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    if API_KEY:
        req.add_header("Authorization", f"Bearer {API_KEY}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    return body if raw else body


def health(timeout: int = 5) -> dict | None:
    """{'status','device','version'} if the backend answers, else None."""
    try:
        return json.loads(_req("/health", timeout=timeout))
    except (urllib.error.URLError, OSError, ValueError):
        return None


def ensure_tunnel(wait_s: float = 15.0) -> dict:
    """Reach the backend, opening an ssh tunnel first if VS_SSH_HOST is set.

    Raises with the actual reason rather than letting the first synthesis fail
    with a bare connection error — the two causes (no tunnel / backend down on
    the host) need different fixes and look identical from here."""
    h = health()
    if h:
        return h
    if not SSH_HOST:
        raise RuntimeError(
            f"VoiceStudio not reachable at {BASE_URL} and VS_SSH_HOST is unset. "
            f"Either start the backend here, or set VS_SSH_HOST to the machine "
            f"running it so the tunnel can be opened.")
    local_port = urlparse(BASE_URL).port or 80
    cmd = ["ssh", "-f", "-N", "-o", "ExitOnForwardFailure=yes",
           "-L", f"{local_port}:127.0.0.1:{REMOTE_PORT}"]
    if SSH_PORT:
        cmd += ["-p", SSH_PORT]
    cmd.append(SSH_HOST)
    subprocess.run(cmd, check=True)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        h = health()
        if h:
            return h
        time.sleep(0.5)
    raise RuntimeError(
        f"tunnel to {SSH_HOST} opened but nothing answers on {BASE_URL}/health — "
        f"the backend is probably not running there "
        f"(start it with `python backend/main.py` in its env).")


def warmup(voice: str | None = None) -> float:
    """Pay the per-server-process warm-up once, deliberately.

    The first call after a server start downloads the AudioSeal watermark
    checkpoint and the second compiles the model — 25 s and 30 s measured. Doing
    that inside the first real segment makes a pipeline look hung, so call this
    before a batch and the cost lands somewhere you expect it."""
    ensure_tunnel()
    t0 = time.time()
    for _ in range(2):
        _req("/v1/audio/speech", {"model": DEFAULT_MODEL,
                                  "voice": voice or DEFAULT_VOICE,
                                  "input": "준비", "response_format": "wav"})
    return time.time() - t0


def speak(text: str, out_wav: str, voice: str | None = None,
          speed: float = 1.0, sample_rate: int = 48000,
          instructions: str | None = None, timeout: int = 180) -> str:
    """Synthesize `text` to `out_wav`, resampled to `sample_rate` (48 kHz to
    match edge_tts_speak, so callers downstream need no change).

    `voice` is a voice-profile id (a clone) or an OpenAI alias. `instructions`
    is a style hint the engine may use; OmniVoice keeps only its voice-design
    tags (e.g. "female, whisper") and ignores other prose.

    Pair with transcribe(out_wav, prompt=text) for caption word-timings, exactly
    as with edge_tts_speak."""
    ensure_tunnel()
    payload = {"model": DEFAULT_MODEL, "voice": voice or DEFAULT_VOICE,
               "input": text, "response_format": "wav"}
    if speed != 1.0:
        payload["speed"] = speed
    if instructions:
        payload["instructions"] = instructions
    audio = _req("/v1/audio/speech", payload, timeout=timeout, raw=True)
    out = Path(out_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".vs24k.wav")
    tmp.write_bytes(audio)
    subprocess.run([config.FFMPEG, "-y", "-loglevel", "error", "-i", str(tmp),
                    "-ar", str(sample_rate), str(out)], check=True)
    tmp.unlink(missing_ok=True)
    return str(out)


def tts_segments(texts: list[str], workdir: str, voice: str | None = None,
                 speed: float = 1.0) -> list[dict]:
    """Per-segment TTS, shaped like dub.tts_segments so /video-dub can swap to it.

    Returns [{'i', 'dur', 'wav', 'words': []}]. NOTE the difference from the
    kokoro path: no word timestamps come back, because this API does not emit
    them. Callers that need word timings should transcribe each segment
    (`transcribe(wav, prompt=text)`) — `assemble_dub` only reads 'dur' and 'wav',
    so the dub itself works without them; burned captions do not."""
    ensure_tunnel()
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, t in enumerate(texts):
        wav = str(work / f"seg{i}.wav")
        speak(t, wav, voice=voice, speed=speed, sample_rate=24000)
        meta.append({"i": i, "dur": _dur(wav), "wav": wav, "words": []})
    return meta


def _dur(path: str) -> float:
    import wave
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def list_voices() -> list[dict]:
    """Every voice the backend offers: OpenAI aliases, engine presets, and any
    voice profile cloned on that host."""
    ensure_tunnel()
    return json.loads(_req("/v1/audio/voices"))["voices"]


def list_profiles() -> list[dict]:
    """Cloned voice profiles on the host, newest first. The `id` of one of these
    is what you put in VS_VOICE (or `speak(voice=...)`) to speak in that voice."""
    ensure_tunnel()
    out = json.loads(_req("/profiles"))
    rows = out if isinstance(out, list) else out.get("profiles", out.get("items", []))
    return sorted(rows, key=lambda r: r.get("created_at") or 0, reverse=True)


def find_profile(name: str) -> dict | None:
    """The newest profile with this exact name, or None. Use before clone() so a
    re-run of a pipeline reuses the voice instead of piling up duplicates."""
    for p in list_profiles():
        if p.get("name") == name:
            return p
    return None


def clone(name: str, ref_audio: str, ref_text: str, language: str = "ko",
          reuse: bool = True, timeout: int = 300) -> dict:
    """Create a voice profile from a reference recording. Returns the profile
    (its `id` is the voice id). With `reuse`, an existing profile of the same
    name is returned untouched rather than cloned again.

    **Only clone a voice you have permission to clone.** A synthetic voice (an
    edge-tts or engine preset render) is unencumbered; a real person's voice is
    not, and VoiceStudio's own licence says the same.

    `ref_audio`: clean speech, 5-15 s recommended, 75 s accepted. OmniVoice reads
    up to 20 s of it and picks the 15 s window with the most speech
    (`best_window`), so a longer clip is not more reference, just more to choose
    from. `ref_text` must be what that clip actually says, in its own language —
    for cross-language cloning keep the transcript in the reference's language
    and write the new script in the target one.

    Measured (2026-09-27): a 16 s Korean reference cloned in one call; synthesis
    with the clone costs the same ~2 s/sentence as the default voice. The clone
    reproduces timbre but NOT pace — output ran 15-20% shorter than the
    reference voice reading the same text, so set `speed` if the pacing matters."""
    ensure_tunnel()
    if reuse:
        existing = find_profile(name)
        if existing:
            return existing
    if not shutil.which("curl"):
        raise RuntimeError("clone() shells out to curl for multipart upload; install curl")
    cmd = ["curl", "-s", "-m", str(timeout), "-X", "POST", f"{BASE_URL}/profiles",
           "-F", f"name={name}", "-F", f"ref_audio=@{ref_audio}",
           "-F", f"ref_text={ref_text}", "-F", f"language={language}",
           "-F", "kind=clone"]
    if API_KEY:
        cmd += ["-H", f"Authorization: Bearer {API_KEY}"]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    prof = json.loads(r.stdout)
    if "id" not in prof:
        raise RuntimeError(f"profile creation failed: {r.stdout[:400]}")
    return prof


def clone_from_tts(name: str, text: str, workdir: str, voice: str,
                   engine: str = "edge", language: str = "ko") -> dict:
    """Clone a voice from a TTS render of `text` — the consent-free way to pin a
    narrator: render ~15 s with an existing preset, then clone that.

    Why bother, when the preset already exists: the preset lives in a cloud
    service (edge-tts). Cloning it once moves the SAME voice onto this host, so
    the series keeps its narrator with nothing leaving the machine."""
    from . import news
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    ref = str(work / f"ref_{name}.wav")
    if engine != "edge":
        raise ValueError(f"unknown engine {engine!r} (only 'edge' so far)")
    news.edge_tts_speak(text, ref, voice=voice)
    subprocess.run([config.FFMPEG, "-y", "-loglevel", "error", "-i", ref,
                    "-ar", "24000", "-ac", "1", ref + ".24k.wav"], check=True)
    return clone(name, ref + ".24k.wav", text, language=language)


def transcribe(audio_path: str, language: str | None = None,
               response_format: str = "verbose_json", timeout: int = 600) -> dict:
    """STT through the same backend (OpenAI /v1/audio/transcriptions).

    An alternative to the faster-whisper path in steps/transcribe.py when the
    VoiceStudio host is already up — it runs whichever ASR engine that host has
    selected (faster-whisper large-v3 by default)."""
    ensure_tunnel()
    import uuid
    boundary = f"----vh{uuid.uuid4().hex}"
    p = Path(audio_path)
    parts = [f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n",
             f"--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n{response_format}\r\n"]
    if language:
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{language}\r\n")
    head = "".join(parts).encode()
    head += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
             f"filename=\"{p.name}\"\r\nContent-Type: application/octet-stream\r\n\r\n").encode()
    body = head + p.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{BASE_URL}/v1/audio/transcriptions", data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    if API_KEY:
        req.add_header("Authorization", f"Bearer {API_KEY}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
