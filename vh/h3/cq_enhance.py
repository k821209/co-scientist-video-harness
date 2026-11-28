"""CQ Enhancer CLI: 긴 영상 -> 5초씩 청킹 -> LTX-2.5 CQ V2 enhance -> fade concat.

전제 조건:
  - LTX 노드가 든 ComfyUI 가 떠 있을 것. 통합 h3 컨테이너면 컨테이너 스왑이 필요 없다.
  - 템플릿 API JSON — 기본값은 **이 파일 옆의 cq_h3_api_template.json**(저장소에 같이 있다).

설정(하드코딩하지 않는다. h3_run.py 와 같은 변수를 쓴다):
  VH_H3_COMFY_HOST   ComfyUI API 주소   (기본 http://localhost:8189)
  VH_H3_HOME         input/ output/ 의 부모 (기본: 있으면 /opt/ComfyUI)
  VH_H3_SSH_HOST     원격 렌더 호스트. **비어 있으면 로컬로 간주**하고 scp 를 쓰지 않는다
  VH_H3_CQ_TEMPLATE  템플릿 경로 override

사용:
  python3 cq_enhance.py --src /path/to/pov_long_all.mp4 --out pov_long_enhanced.mp4
  옵션:
    --strength 0.7    (CQ V2 LoRA 강도)
    --chunk-frames 153 (한 청크당 로드 프레임 수, 30fps 기준)
    --fade-frames 4    (청크 경계 fade in/out 프레임)
    --keep-audio       (원본 오디오 재부착)
    --host http://<comfyui-host>:8189   (또는 VH_H3_COMFY_HOST)

파이프:
  1) 원본 fps 30 으로 표준화 후 chunk_frames 씩 슬라이스
  2) 각 청크를 LTX25 input 으로 업로드
  3) API 큐잉 후 결과 poll
  4) 결과 mp4 들을 fade concat
  5) --keep-audio 이면 원본 오디오 mux
"""
import argparse, json, os, subprocess, sys, tempfile, time, urllib.request, urllib.error, uuid
from pathlib import Path

# imageio-ffmpeg 번들 (호스트에 apt ffmpeg 없음)
try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
    FFPROBE = FFMPEG.replace("ffmpeg-", "ffprobe-") if os.path.exists(
        FFMPEG.replace("ffmpeg-", "ffprobe-")) else "ffprobe"
except ImportError:
    FFMPEG, FFPROBE = "ffmpeg", "ffprobe"

# ★주소·경로를 박아 두지 않는다 — 이 저장소는 공개다. h3_run.py 와 같은 변수를 쓴다.
#   (2026-11-28: 예전 판은 사설 IP·호스트명·홈 경로가 상수에 박혀 있어 저장소에 못 들어왔다.
#    그 바람에 이 파일만 docs/ 에 남아 h3_run.py --cq-enhance 가 정본 경로에서 죽었다.)
# 통합 h3 컨테이너(:8189)면 LTX 노드·모델에 다 닿으므로 컨테이너 스왑이 필요 없다.
HOST_DEFAULT = os.environ.get("VH_H3_COMFY_HOST", "http://localhost:8189")
RENDER_HOST = os.environ.get("VH_H3_SSH_HOST", "")      # 비면 로컬


def _io_dir(kind):
    """ComfyUI 의 input/ output/ — $VH_H3_HOME 아래, 없으면 컨테이너 안 경로."""
    home = os.environ.get("VH_H3_HOME", "").rstrip("/")
    return f"{home}/{kind}" if home else f"/opt/ComfyUI/{kind}"


LTX25_HOST = RENDER_HOST
LTX25_INPUT_DIR = _io_dir("input")
LTX25_OUTPUT_DIR = _io_dir("output")
TEMPLATE_PATH = os.environ.get(
    "VH_H3_CQ_TEMPLATE",
    str(Path(__file__).resolve().parent / "cq_h3_api_template.json"))


def _is_local_ltx25():
    """로컬에서 도는가 — 원격 호스트 지정이 없거나, input/output 이 여기 있으면 로컬."""
    if not RENDER_HOST:
        return True
    return os.path.isdir(LTX25_INPUT_DIR) and os.path.isdir(LTX25_OUTPUT_DIR)


LOCAL_LTX25 = _is_local_ltx25()


def sh(cmd, check=True, capture=False):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), check=check,
                       capture_output=capture, text=True)
    return r.stdout if capture else None


def probe(path):
    """PyAV probe: (duration_sec, fps, width, height, has_audio)"""
    import av
    c = av.open(path)
    v = c.streams.video[0]
    dur = float(v.duration * v.time_base) if v.duration else float(c.duration / av.time_base)
    fps = float(v.average_rate)
    W, H = v.width, v.height
    has_audio = len(c.streams.audio) > 0
    c.close()
    return dur, fps, W, H, has_audio


def slice_video(src, out_dir, chunk_seconds=5.0, src_has_audio=True):
    """원본 -> 30fps 표준화 -> chunk_seconds 초씩 정확히 분해 (프레임 단위).

    ffmpeg -segment_time 은 keyframe 경계에서만 자르므로 부정확 → av 로 직접 분해.
    VHS_LoadVideo 가 audio 스트림 필수라 무음이라도 유지."""
    # 1) 30fps 표준화 (ffmpeg 로 리인코드, tone/color 유지)
    tmp30 = os.path.join(out_dir, "_src_30fps.mp4")
    if src_has_audio:
        sh(f"{FFMPEG} -y -i {src} -r 30 -vsync cfr -c:v libx264 -crf 15 -preset veryfast "
           f"-pix_fmt yuv420p -c:a aac -b:a 128k {tmp30}")
    else:
        sh(f"{FFMPEG} -y -i {src} -f lavfi -i anullsrc=r=44100:cl=stereo "
           f"-shortest -r 30 -vsync cfr -c:v libx264 -crf 15 -preset veryfast "
           f"-pix_fmt yuv420p -c:a aac -b:a 96k {tmp30}")

    # 2) 프레임 단위 정확 청킹 (av 로 video-only 저장)
    import av
    from fractions import Fraction
    chunk_frames = int(round(chunk_seconds * 30))
    inp = av.open(tmp30)
    vin = inp.streams.video[0]
    vframes = [f for f in inp.decode(video=0)]
    W, H = vin.width, vin.height
    inp.close()

    chunks = []
    n_chunks = (len(vframes) + chunk_frames - 1) // chunk_frames
    for i in range(n_chunks):
        s, e = i * chunk_frames, min((i + 1) * chunk_frames, len(vframes))
        # 마지막 청크가 너무 짧으면 (0.5초 미만) 스킵 — LTX latent 최소 요구
        if (e - s) < 15:  # 0.5초 @ 30fps
            print(f"  chunk {i}: 너무 짧아 스킵 ({e-s}f)")
            continue
        vo_only = os.path.join(out_dir, f"chunk_{i:03d}_v.mp4")
        oc = av.open(vo_only, "w")
        ov = oc.add_stream("libx264", rate=Fraction(30))
        ov.width, ov.height, ov.pix_fmt = W, H, "yuv420p"
        ov.options = {"crf": "15", "preset": "veryfast"}
        for f in vframes[s:e]:
            for pkt in ov.encode(f):
                oc.mux(pkt)
        for pkt in ov.encode(None):
            oc.mux(pkt)
        oc.close()
        # ffmpeg 로 무음 audio 붙임
        out_path = os.path.join(out_dir, f"chunk_{i:03d}.mp4")
        sh(f"{FFMPEG} -y -i {vo_only} -f lavfi -i anullsrc=r=44100:cl=stereo "
           f"-shortest -c:v copy -c:a aac -b:a 96k {out_path}")
        os.remove(vo_only)
        chunks.append(out_path)

    os.remove(tmp30)
    return chunks


def upload_to_ltx25(local_path, remote_name):
    """LTX25 input 으로 복사 (같은 호스트면 cp, 원격이면 scp)."""
    dst = f"{LTX25_INPUT_DIR}/{remote_name}"
    if LOCAL_LTX25:
        sh(f"cp {local_path} {dst}")
    else:
        sh(f"scp {local_path} {LTX25_HOST}:{dst}")


def fetch_from_ltx25(remote_name, local_path):
    src = f"{LTX25_OUTPUT_DIR}/{remote_name}"
    if LOCAL_LTX25:
        sh(f"cp {src} {local_path}")
    else:
        sh(f"scp {LTX25_HOST}:{src} {local_path}")


def load_template():
    if LOCAL_LTX25:
        return json.load(open(TEMPLATE_PATH))
    r = subprocess.run(f"ssh {LTX25_HOST} cat {TEMPLATE_PATH}",
                       shell=True, check=True, capture_output=True, text=True)
    return json.loads(r.stdout)


def queue(host, prompt, client_id):
    """POST /prompt, prompt_id 반환."""
    data = json.dumps({"prompt": prompt, "client_id": client_id}).encode()
    req = urllib.request.Request(host + "/prompt", data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=60).read()
        return json.loads(r)["prompt_id"]
    except urllib.error.HTTPError as e:
        print("HTTP ERR", e.code, e.read().decode()[:1500])
        raise


def wait_done(host, pid, timeout=1200, poll=15):
    t0 = time.time()
    while True:
        if time.time() - t0 > timeout:
            raise TimeoutError(f"prompt {pid} timeout")
        time.sleep(poll)
        h = json.loads(urllib.request.urlopen(f"{host}/history/{pid}", timeout=30).read())
        if pid in h:
            st = h[pid].get("status", {})
            ss = st.get("status_str")
            if ss:
                if ss != "success":
                    for m in st.get("messages", [])[-3:]:
                        print("  !", str(m)[:400])
                    raise RuntimeError(f"prompt failed: {ss}")
                outs = h[pid].get("outputs", {})
                for k, v in outs.items():
                    gifs = v.get("gifs") or v.get("images") or []
                    if gifs:
                        return gifs[0]["filename"]
                raise RuntimeError("no output filename in history")


def enhance_chunk(host, chunk_local, chunk_remote_name, out_prefix, strength, seed):
    """단일 청크 enhance."""
    upload_to_ltx25(chunk_local, chunk_remote_name)
    wf = load_template()
    wf["5060"]["inputs"]["video"] = chunk_remote_name
    wf["5060"]["inputs"]["frame_load_cap"] = 153  # 5초 @30fps
    wf["5120"]["inputs"]["strength_model"] = strength
    wf["5076"]["inputs"]["filename_prefix"] = out_prefix
    wf["5076"]["inputs"]["format"] = "video/h264-mp4"  # libx264 (컨테이너에 nvenc 없음)
    wf["4832"]["inputs"]["noise_seed"] = seed
    pid = queue(host, wf, f"cq_{uuid.uuid4().hex[:8]}")
    fn = wait_done(host, pid)
    return fn


def fade_concat(chunk_paths, out_path, fps=30, fade_frames=4, drop_first=0):
    """검은 fade in/out 넣어서 concat.
    각 청크 앞/뒤 fade_frames 프레임을 검게 감쇄 → 자연스러운 이음매."""
    import av, numpy as np
    from fractions import Fraction

    all_frames = []
    for i, p in enumerate(chunk_paths):
        c = av.open(p)
        skip = drop_first if i > 0 else 0
        frames = []
        for j, f in enumerate(c.decode(video=0)):
            if j < skip:
                continue
            frames.append(f.to_ndarray(format="rgb24"))
        c.close()
        fn = min(fade_frames, len(frames) // 2)
        # 양 끝 프레임이 정확히 0 (완전 검은) 이어야 컷 튐 없음
        if i > 0 and fn > 0:  # 앞 fade in
            for k in range(fn):
                w = k / (fn - 1) if fn > 1 else 0.0
                frames[k] = (frames[k].astype(np.float32) * w).clip(0, 255).astype(np.uint8)
        if i < len(chunk_paths) - 1 and fn > 0:  # 뒤 fade out
            for k in range(fn):
                w = k / (fn - 1) if fn > 1 else 0.0
                idx = len(frames) - 1 - k
                frames[idx] = (frames[idx].astype(np.float32) * w).clip(0, 255).astype(np.uint8)
        all_frames.extend(frames)

    H, W = all_frames[0].shape[:2]
    oc = av.open(out_path, "w")
    ov = oc.add_stream("libx264", rate=Fraction(fps))
    ov.width, ov.height, ov.pix_fmt = W, H, "yuv420p"
    ov.options = {"crf": "17", "preset": "medium"}
    for arr in all_frames:
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr), format="rgb24")
        for pkt in ov.encode(vf):
            oc.mux(pkt)
    for pkt in ov.encode(None):
        oc.mux(pkt)
    oc.close()


def mux_audio(video_only, audio_src, out_path):
    """audio_src 의 오디오를 video_only 에 붙임."""
    sh(f"{FFMPEG} -y -i {video_only} -i {audio_src} -c:v copy -c:a aac -b:a 192k "
       f"-map 0:v:0 -map 1:a:0 -shortest {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="입력 mp4 (H3 결과)")
    ap.add_argument("--out", required=True, help="출력 mp4")
    ap.add_argument("--strength", type=float, default=0.7)
    ap.add_argument("--chunk-seconds", type=float, default=5.0)
    ap.add_argument("--fade-frames", type=int, default=4)
    ap.add_argument("--keep-audio", action="store_true")
    ap.add_argument("--host", default=HOST_DEFAULT)
    ap.add_argument("--seed", type=int, default=1123584371898876)
    a = ap.parse_args()

    dur, fps, W, H, has_audio = probe(a.src)
    print(f"src: {a.src} ({dur:.1f}s, {fps:.1f}fps, {W}x{H}, audio={has_audio})")

    tag = uuid.uuid4().hex[:8]
    with tempfile.TemporaryDirectory(prefix=f"cq_{tag}_") as tmpd:
        # 1) chunk
        chunks_local = slice_video(a.src, tmpd, a.chunk_seconds, src_has_audio=has_audio)
        print(f"sliced into {len(chunks_local)} chunks (~{a.chunk_seconds}s each)")

        # 2) enhance each
        enhanced_local = []
        for i, cl in enumerate(chunks_local):
            remote_name = f"cq_{tag}_c{i:03d}.mp4"
            out_prefix = f"cq_{tag}_c{i:03d}"
            print(f"  [{i+1}/{len(chunks_local)}] enhance ...", flush=True)
            t0 = time.time()
            fn = enhance_chunk(a.host, cl, remote_name, out_prefix,
                               a.strength, a.seed + i)
            print(f"    -> {fn} ({time.time()-t0:.1f}s)")
            local_out = os.path.join(tmpd, f"enh_{i:03d}.mp4")
            fetch_from_ltx25(fn, local_out)
            enhanced_local.append(local_out)

        # 3) fade concat
        no_audio = a.out if not a.keep_audio else a.out + ".noaudio.mp4"
        fade_concat(enhanced_local, no_audio, fps=30, fade_frames=a.fade_frames)
        print(f"concat -> {no_audio}")

        # 4) audio mux
        if a.keep_audio and has_audio:
            mux_audio(no_audio, a.src, a.out)
            os.remove(no_audio)
            print(f"muxed audio -> {a.out}")

    print("DONE")


if __name__ == "__main__":
    main()
