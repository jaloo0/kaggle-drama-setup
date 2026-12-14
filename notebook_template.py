"""Builds the Kaggle notebook the dashboard pushes.

It is derived from YOUR LTX-2.5 notebook (ltx_base.ipynb):
  Cell 1  payload + helpers, then your Step 1 (install + weights), unchanged
  Cell 2  your Step 2 engine with the Gradio UI cut out and a batch driver added:
          renders every scene (LTX makes video AND audio), verifies, chains last frames
  Cell 3  stitching: normalise, loudness-match, crossfade, whisper captions, final encode, thumbnail
Results land in /kaggle/working so the dashboard can download them with `kaggle kernels output`.
"""
import base64
import json
from pathlib import Path

BASE_NOTEBOOK = Path(__file__).parent / "ltx_base.ipynb"

# --------------------------------------------------------------------------------------
# CELL 1  (helpers + Step 1)
# --------------------------------------------------------------------------------------
CELL1 = r"""
# ===== AutoDrama | CELL 1: payload, helpers, then LTX-2.5 setup (your Step 1, unchanged) =====
import base64, gc, json, os, pathlib, shutil, subprocess, sys, time, traceback

PAYLOAD = json.loads(base64.b64decode("__PAYLOAD__").decode("utf-8"))
RUN_ID, SCENES, CFG = PAYLOAD["run_id"], PAYLOAD["scenes"], PAYLOAD["config"]
WORK, TMP = pathlib.Path("/kaggle/working"), pathlib.Path("/kaggle/tmp")
for _d in (WORK, TMP):
    _d.mkdir(parents=True, exist_ok=True)

def sh(cmd, check=True):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)

def write_result(status, **extra):
    (WORK / "result.json").write_text(json.dumps({"run_id": RUN_ID, "status": status, **extra}, indent=2))

class guard:
    # Records any failure in result.json (the dashboard shows it), then re-raises so Kaggle ends the run
    # as ERROR and GPU billing stops.
    def __init__(self, name): self.name = name
    def __enter__(self): return self
    def __exit__(self, et, ev, tb):
        if et is not None:
            write_result("error", cell=self.name, error=f"{et.__name__}: {ev}",
                         trace="".join(traceback.format_exception(et, ev, tb))[-4000:])
            if issubclass(et, SystemExit):
                raise RuntimeError(str(ev)) from None
        return False

def run_step(name, b64):
    exec(compile(base64.b64decode(b64).decode("utf-8"), f"<{name}>", "exec"), globals())

def _probe(path, args):
    r = subprocess.run(["ffprobe", "-v", "error", *args, str(path)], capture_output=True, text=True)
    return r.stdout.strip()

def probe_duration(path):
    try:
        return float(_probe(path, ["-show_entries", "format=duration", "-of", "default=nw=1:nk=1"]))
    except ValueError:
        return 0.0

def has_stream(path, kind):          # kind: "v" or "a"
    return bool(_probe(path, ["-select_streams", kind, "-show_entries", "stream=codec_type", "-of", "csv=p=0"]))

def video_size(path):
    w, h = _probe(path, ["-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0"]).split("x")[:2]
    return int(w), int(h)

write_result("running", progress="setup: installing dependencies and downloading model weights")
with guard("setup"):
    run_step("ltx_step1_setup", "__STEP1__")
"""

# --------------------------------------------------------------------------------------
# CELL 2  (Step 2 engine, batch mode)
# --------------------------------------------------------------------------------------
CELL2 = r"""
# ===== AutoDrama | CELL 2: LTX-2.5 engine in batch mode (your Step 2, Gradio UI replaced by a scene loop) =====
with guard("generate"):
    write_result("running", progress="generating scenes with LTX-2.5 (video + audio)")
    (TMP / "batch_input.json").write_text(json.dumps({"scenes": SCENES, "config": CFG}))
    if PAYLOAD.get("character_image_b64"):
        (TMP / "character_ref.jpg").write_bytes(base64.b64decode(PAYLOAD["character_image_b64"]))
    (TMP / "batch_result.json").unlink(missing_ok=True)

    run_step("ltx_step2_engine", "__STEP2__")

    if "rc" not in globals() or rc != 0:
        raise RuntimeError("The LTX engine stopped before finishing all scenes (see the log above).")
    if not (TMP / "batch_result.json").exists():
        raise RuntimeError("The LTX engine exited without writing batch_result.json.")
    print("\nAll scenes rendered:", [c["path"] for c in json.loads((TMP / "batch_result.json").read_text())["clips"]], flush=True)
"""

# Replaces the Gradio UI section inside the engine script (runs after the model is loaded).
BATCH_DRIVER = r"""# ==== AutoDrama batch driver: replaces the Gradio UI. Renders every scene (video + audio), chaining last frames ====
import json as _json

BATCH = _json.load(open("/kaggle/tmp/batch_input.json"))
SCENES, CFG = BATCH["scenes"], BATCH["config"]
OUTPUT_DIR = "/kaggle/tmp/clips"          # generate_video() saves its MP4s here (kept out of the Kaggle output panel)
os.makedirs(OUTPUT_DIR, exist_ok=True)
REF_PATH, LAST_FRAME = "/kaggle/tmp/character_ref.jpg", "/kaggle/tmp/last_frame.png"
BATCH_RESULT = "/kaggle/tmp/batch_result.json"
DUR_LABELS = {2: "2 s (49 frames)", 3: "3 s (73 frames)", 5: "5 s (121 frames)", 8: "8 s (193 frames)", 10: "10 s (241 frames)"}


def dur_label(sec):
    return DUR_LABELS[min(DUR_LABELS, key=lambda k: abs(k - float(sec or 5)))]


def _ffprobe(path, args):
    r = subprocess.run(["ffprobe", "-v", "error", *args, str(path)], capture_output=True, text=True)
    return r.stdout.strip()


def probe_duration(path):
    try:
        return float(_ffprobe(path, ["-show_entries", "format=duration", "-of", "default=nw=1:nk=1"]))
    except ValueError:
        return 0.0


def has_stream(path, kind):
    return bool(_ffprobe(path, ["-select_streams", kind, "-show_entries", "stream=codec_type", "-of", "csv=p=0"]))


def verify_clip(path):
    # exists, > 100 KB, duration > 0, and it really has BOTH a video and an audio stream
    ok = bool(path) and os.path.exists(path) and os.path.getsize(path) > 100 * 1024 and probe_duration(path) > 0
    return ok and has_stream(path, "v") and has_stream(path, "a")


def build_prompt(sc):
    # LTX-2.5 makes the soundtrack from the prompt: put the speech and the sounds in it.
    parts = [CFG["character_description"], sc["visual_prompt"].strip(), "Camera: " + sc["camera"].strip().rstrip(".") + "."]
    for d in sc.get("dialogue") or []:
        parts.append(d["speaker"] + ' says: "' + d["line"].strip() + '"')
    cues = ", ".join(sc.get("sound_cues") or [])
    if cues:
        parts.append("Sound: " + cues + ".")
    if CFG.get("style"):
        parts.append(CFG["style"])
    return " ".join(p.strip() for p in parts if p and p.strip())


def free_vram():
    gc.collect()
    for dev in range(torch.cuda.device_count()):
        with torch.cuda.device(dev):
            torch.cuda.empty_cache()


def generate_in_thread(*args):
    # same pattern as the UI's job worker: CUDA device and grad mode are per thread
    box = {}

    def work():
        try:
            torch.cuda.set_device(MAIN_DEV)
            box["r"] = generate_video(*args)
        except BaseException as e:
            box["r"] = (None, "Error: " + str(e))

    t = threading.Thread(target=work)
    t.start()
    t.join()
    return box["r"]


def extract_last_frame(clip):
    if os.path.exists(LAST_FRAME):
        os.remove(LAST_FRAME)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.05", "-i", clip, "-update", "1", "-q:v", "2", LAST_FRAME])
    return os.path.exists(LAST_FRAME) and os.path.getsize(LAST_FRAME) > 0


def run_batch():
    ref_img = Image.open(REF_PATH).convert("RGB") if os.path.exists(REF_PATH) else None
    have_last, clips = False, []
    n = len(SCENES)
    for i, sc in enumerate(SCENES):
        continues = i > 0 and sc.get("continues_from_previous", True) and have_last
        if continues:
            start, start_name = Image.open(LAST_FRAME).convert("RGB"), "last frame of the previous scene"
        elif ref_img is not None and (i == 0 or CFG.get("hard_cut_start") == "reference"):
            start, start_name = ref_img, "character reference"
        else:
            start, start_name = None, "text only"
        prompt = build_prompt(sc)
        print("\n" + "#" * 70 + "\n# Scene " + str(i + 1) + "/" + str(n) + " | start: " + start_name + "\n" + "#" * 70, flush=True)

        final, status = None, ""
        for attempt in (1, 2):                       # verify; retry once; then abort
            seed = -1 if int(CFG["seed"]) < 0 else int(CFG["seed"]) + i * 101 + (attempt - 1) * 17
            path, status = generate_in_thread(prompt, start, None, dur_label(sc.get("duration_sec", 5)),
                                              CFG["resolution"], CFG["aspect"], int(CFG["steps"]), seed)
            if verify_clip(path):
                final = path
                break
            print("[verify] scene " + str(i + 1) + " attempt " + str(attempt) + " failed: " + str(status), flush=True)
            free_vram()
        if final is None:
            raise RuntimeError("Scene " + str(i + 1) + " failed verification after a retry: " + str(status))

        target = os.path.join(OUTPUT_DIR, "scene_%02d.mp4" % (i + 1))
        os.replace(final, target)
        have_last = extract_last_frame(target)
        free_vram()
        clips.append({"scene": i + 1, "path": target, "duration": probe_duration(target)})
        _json.dump({"ok": False, "clips": clips}, open(BATCH_RESULT, "w"))
        print("[ok] scene " + str(i + 1) + ": " + target + " (" + str(round(clips[-1]["duration"], 1)) + " s, video + audio)", flush=True)

    _json.dump({"ok": True, "clips": clips}, open(BATCH_RESULT, "w"))


try:
    run_batch()
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    os._exit(1)
sys.stdout.flush()
os._exit(0)      # release both GPUs immediately; the notebook continues with the stitching cell
"""

# --------------------------------------------------------------------------------------
# CELL 3  (stitching and post-processing)
# --------------------------------------------------------------------------------------
CELL3 = r"""
# ===== AutoDrama | CELL 3: stitch, loudness-match, crossfade, captions, final encode, thumbnail =====
with guard("stitch"):
    write_result("running", progress="stitching the episode")
    import difflib, re

    batch = json.loads((TMP / "batch_result.json").read_text())
    clips = sorted(batch["clips"], key=lambda c: c["scene"])
    if not clips:
        raise RuntimeError("No clips to stitch")
    FINAL, ASS, SRT = WORK / "final_episode.mp4", TMP / "captions.ass", WORK / "captions.srt"

    # 1) verify every clip (video AND audio) ---------------------------------------------------
    for c in clips:
        p = pathlib.Path(c["path"])
        if not (p.exists() and p.stat().st_size > 100 * 1024 and probe_duration(p) > 0 and has_stream(p, "v") and has_stream(p, "a")):
            raise RuntimeError(f"Clip {p.name} is missing or has no video/audio stream")

    # 2) normalise: same size, 24 fps, 48 kHz stereo, and per-clip loudness so the volume doesn't jump between scenes
    W, H = video_size(clips[0]["path"])
    W, H = W - W % 2, H - H % 2
    NORM = TMP / "norm"
    NORM.mkdir(exist_ok=True)
    norm = []
    for c in clips:
        src = pathlib.Path(c["path"])
        out = NORM / src.name
        vf = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24,format=yuv420p"
        af = ("loudnorm=I=-16:TP=-1.5:LRA=11," if CFG["loudnorm"] else "") + "aresample=48000"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vf", vf, "-af", af, "-ac", "2",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-c:a", "aac", "-b:a", "192k", str(out)], check=True)
        norm.append({"scene": c["scene"], "path": out, "dur": probe_duration(out)})
    print(f"Normalised {len(norm)} clips to {W}x{H}", flush=True)

    # 3) timeline (crossfades overlap neighbouring clips) --------------------------------------
    xf = float(CFG["crossfade"]) if len(norm) > 1 else 0.0
    if xf > 0:
        xf = min(xf, min(n["dur"] for n in norm) / 2)
    starts, t = [], 0.0
    for k, n in enumerate(norm):
        starts.append(t)
        t += n["dur"] - (xf if k < len(norm) - 1 else 0.0)
    TOTAL = t

    # 4) captions: faster-whisper on each clip's generated speech -> .ass (burned) + .srt (sidecar)
    events = []
    if CFG["captions"]:
        sh("pip install -q faster-whisper")
        from faster_whisper import WhisperModel
        _wm = {}

        def transcribe(path):
            for dev in ("cuda", "cpu"):
                try:
                    if dev not in _wm:
                        _wm[dev] = WhisperModel(CFG["whisper_model"], device=dev, compute_type="float16" if dev == "cuda" else "int8")
                    segs, _ = _wm[dev].transcribe(str(path), vad_filter=True)
                    return [(s.start, s.end, s.text.strip()) for s in segs if s.text.strip() and s.no_speech_prob < 0.7]
                except Exception as e:
                    print(f"[whisper:{dev}] failed: {e}", flush=True)
            return []

        def clean(s):
            return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()

        def match_script(text, lines):
            # align with the script: if whisper heard (roughly) a scripted line, caption the scripted spelling
            best = max(lines, key=lambda l: difflib.SequenceMatcher(None, clean(text), clean(l)).ratio())
            return best if difflib.SequenceMatcher(None, clean(text), clean(best)).ratio() >= 0.55 else text

        for k, n in enumerate(norm):
            lines = [d["line"] for d in SCENES[n["scene"] - 1].get("dialogue") or []]
            if not lines:
                continue
            wav = TMP / f"cap_{k}.wav"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(n["path"]), "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True)
            segs = transcribe(wav)
            if not segs:
                print(f"[warn] no speech detected in scene {n['scene']}: no captions for it", flush=True)
            for s, e, text in segs:
                events.append((starts[k] + s, min(starts[k] + e, starts[k] + n["dur"]), match_script(text, lines)))

    def ass_ts(x):
        cs = int(round(max(x, 0) * 100)); h, cs = divmod(cs, 360000); m, cs = divmod(cs, 6000); s, cs = divmod(cs, 100)
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

    def srt_ts(x):
        ms = int(round(max(x, 0) * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    if events:
        fs, mv = max(18, int(H * 0.055)), int(H * 0.06)
        ASS.write_text(
            f"[Script Info]\nScriptType: v4.00+\nPlayResX: {W}\nPlayResY: {H}\nWrapStyle: 0\n\n"
            "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
            "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Default,DejaVu Sans,{fs},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,2,1,2,40,40,{mv},1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            + "".join(f"Dialogue: 0,{ass_ts(s)},{ass_ts(e)},Default,,0,0,0,,{tx}\n" for s, e, tx in events))
        SRT.write_text("".join(f"{i}\n{srt_ts(s)} --> {srt_ts(e)}\n{tx}\n\n" for i, (s, e, tx) in enumerate(events, 1)))

    # 5) final: join + crossfade + fades + burned captions + loudness-matched audio, in ONE encode ------------
    fade = float(CFG["fade"])

    def verify_final():
        return (FINAL.exists() and FINAL.stat().st_size > 100 * 1024 and has_stream(FINAL, "v") and has_stream(FINAL, "a")
                and abs(probe_duration(FINAL) - TOTAL) < 1.5)

    def assemble(with_captions):
        pv, pa = [], []
        if with_captions:
            pv.append(f"ass={ASS}")
        if fade > 0:
            fo = max(TOTAL - fade, 0)
            pv += [f"fade=t=in:st=0:d={fade}", f"fade=t=out:st={fo:.3f}:d={fade}"]
            pa += [f"afade=t=in:st=0:d={fade}", f"afade=t=out:st={fo:.3f}:d={fade}"]
        if xf > 0:
            inputs = [x for n in norm for x in ("-i", str(n["path"]))]
            fc, v, a, L = [], "[0:v]", "[0:a]", norm[0]["dur"]
            for k in range(1, len(norm)):
                fc.append(f"{v}[{k}:v]xfade=transition=fade:duration={xf:.3f}:offset={L - xf:.3f}[v{k}]")
                fc.append(f"{a}[{k}:a]acrossfade=d={xf:.3f}[a{k}]")
                v, a, L = f"[v{k}]", f"[a{k}]", L + norm[k]["dur"] - xf
            fc.append(f"{v}{','.join(pv) if pv else 'null'}[vout]")
            fc.append(f"{a}{','.join(pa) if pa else 'anull'}[aout]")
            src_args = inputs + ["-filter_complex", ";".join(fc), "-map", "[vout]", "-map", "[aout]"]
        else:
            lst = TMP / "concat.txt"
            lst.write_text("".join(f"file '{n['path']}'\n" for n in norm))
            src_args = ["-f", "concat", "-safe", "0", "-i", str(lst)] + (["-vf", ",".join(pv)] if pv else []) + (["-af", ",".join(pa)] if pa else [])
        cmd = ["ffmpeg", "-y", "-loglevel", "error", *src_args, "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(FINAL)]
        return subprocess.run(cmd).returncode == 0 and verify_final()

    captions_burned = bool(events) and assemble(True)
    if not captions_burned:
        if events:
            print("[warn] caption burn failed (libass missing?). Rendering without burned captions; captions.srt is still provided.", flush=True)
        if not assemble(False):
            raise RuntimeError("final_episode.mp4 failed verification")

    # 6) extras + tidy the Kaggle output (only the deliverables stay in /kaggle/working) ----------------------
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{min(1.5, TOTAL / 2):.2f}", "-i", str(FINAL), "-frames:v", "1", "-q:v", "2", str(WORK / "thumbnail.jpg")])
    (WORK / "scenes.json").write_text(json.dumps(SCENES, indent=2))
    for junk in ("Wan2GP", "outputs", "__pycache__", "run_ltx25.py", "ltx25_settings.json"):
        p = WORK / junk
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)

    write_result("complete", duration_sec=round(probe_duration(FINAL), 1), scenes=len(norm), size_mb=round(FINAL.stat().st_size / 1e6, 1),
                 resolution=f"{W}x{H}", captions_burned=captions_burned, crossfade=xf, files=sorted(p.name for p in WORK.iterdir()))
    print(f"Done: {FINAL} | {FINAL.stat().st_size / 1e6:.1f} MB | {probe_duration(FINAL):.1f}s | captions burned: {captions_burned}", flush=True)
    print("Notebook finished: the session ends here, so GPU billing stops.", flush=True)
"""


# --------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------
def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _base_steps():
    nb = json.loads(BASE_NOTEBOOK.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    step1 = next((c for c in code if "Step 1: Setup" in c.splitlines()[0]), None)
    step2 = next((c for c in code if "Step 2: Launch" in c.splitlines()[0]), None)
    if not step1 or not step2:
        raise ValueError("ltx_base.ipynb: could not find the 'Step 1: Setup' and 'Step 2: Launch' code cells.")
    return step1, step2


def make_headless_step2(step2: str) -> str:
    """Cut the Gradio UI + tunnel section out of the engine script and put the batch driver in its place."""
    start_marker = "# ==== Gradio UI (AIQUEST Academy branding) ===="
    end_marker = "\n'''\n\nwith open(\"run_ltx25.py\""
    if start_marker not in step2 or end_marker not in step2:
        raise ValueError("ltx_base.ipynb Step 2 has changed: the Gradio section markers were not found, so the "
                         "batch driver can't be spliced in. Update make_headless_step2() for this notebook version.")
    i, j = step2.index(start_marker), step2.index(end_marker)
    return step2[:i] + BATCH_DRIVER + step2[j:]


def build_notebook(payload: dict) -> dict:
    step1, step2 = _base_steps()
    payload_b64 = _b64(json.dumps(payload))
    sources = [
        CELL1.replace("__PAYLOAD__", payload_b64).replace("__STEP1__", _b64(step1)),
        CELL2.replace("__STEP2__", _b64(make_headless_step2(step2))),
        CELL3,
    ]
    return {
        "cells": [
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
             "source": s.strip("\n").splitlines(keepends=True)}
            for s in sources
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            # same accelerator block as the LTX notebook (GPU T4 x2, internet on)
            "kaggle": {"accelerator": "nvidiaTeslaT4", "dataSources": [], "isGpuEnabled": True,
                       "isInternetEnabled": True, "language": "python", "sourceType": "notebook"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
