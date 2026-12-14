"""AutoDrama Studio - Streamlit control panel for LTX-2.5 (video + audio in one pass).

Gemini (shot list)  ->  Kaggle GPU notebook (LTX-2.5 scenes, stitch, captions)  ->  video back in this dashboard.
"""
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import streamlit as st
from PIL import Image
from pydantic import BaseModel

from notebook_template import build_notebook

st.set_page_config(page_title="AutoDrama Studio", page_icon="🎬", layout="wide")

POLL_SECONDS = 30
STALE_GRACE_SECONDS = 90   # ignore terminal statuses right after a push (they may belong to the previous version)
# These labels must match the engine's own tables in your LTX notebook.
RESOLUTIONS = ["384p (fastest)", "480p (recommended)", "704p (high quality, slow)", "1088p (very slow)"]
ASPECTS = ["16:9 Landscape", "9:16 Portrait", "1:1 Square", "4:3 Standard", "3:4 Portrait"]


# ---------------------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------------------
def secret(name: str, default: str = "") -> str:
    try:
        v = st.secrets.get(name)
    except Exception:
        v = None
    return str(v) if v else os.environ.get(name, default)


# ---------------------------------------------------------------------------------------
# Gemini: story idea -> structured shot list
# ---------------------------------------------------------------------------------------
class DialogueLine(BaseModel):
    speaker: str
    line: str


class Scene(BaseModel):
    title: str
    visual_prompt: str
    camera: str
    duration_sec: int
    continues_from_previous: bool
    dialogue: list[DialogueLine]
    sound_cues: list[str]


class ShotList(BaseModel):
    episode_title: str
    character_description: str
    scenes: list[Scene]


SYSTEM_PROMPT = """You are a storyboard writer for an AI video model (LTX-2.5) that generates video AND synchronized audio
(speech, sound effects, ambience) from a text prompt. Break the story into a shot list. Rules:
- Every scene is ONE continuous shot. duration_sec must be one of 3, 5 or 8 (5 is the default; 8 only for a slow beat).
- visual_prompt: concrete, present tense, purely visual (setting, lighting, subject, action, expression). No quoted dialogue in it.
- camera: one short phrase (e.g. "slow push-in, eye level", "static wide shot").
- continues_from_previous: true if the shot continues seamlessly from the previous scene's last frame (same place, same moment);
  false for a hard cut / new location / time jump. The first scene is always false.
- dialogue: lines that can be SPOKEN within the scene's duration (about 2.5 words per second, at most 2 short lines); may be empty.
  Use consistent speaker names (first names).
- sound_cues: short ambient / sound-effect notes (e.g. "waves crashing", "distant foghorn"); may be empty.
- character_description: ONE sentence with the main character's fixed look (age, hair, clothing) AND voice
  (e.g. "a low, calm, slightly hoarse male voice"), prepended to every scene so the character stays consistent.
"""


def generate_shot_list(idea: str, n_scenes: int, genre: str, model: str) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=secret("GEMINI_API_KEY"))
    resp = client.models.generate_content(
        model=model,
        contents=f"Genre/tone: {genre}\nNumber of scenes: {n_scenes}\n\nStory idea / episode outline:\n{idea}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=ShotList,
            temperature=0.8,
        ),
    )
    if getattr(resp, "parsed", None) is not None:
        data = resp.parsed.model_dump()
    else:
        data = json.loads(re.sub(r"^```(?:json)?|```$", "", resp.text.strip(), flags=re.M).strip())
    for i, sc in enumerate(data["scenes"]):
        sc["duration_sec"] = min((2, 3, 5, 8, 10), key=lambda k: abs(k - int(sc.get("duration_sec") or 5)))
        if i == 0:
            sc["continues_from_previous"] = False
    return data


# ---------------------------------------------------------------------------------------
# Kaggle CLI wrappers
# ---------------------------------------------------------------------------------------
def kaggle_cmd() -> list[str]:
    local = Path(sys.executable).parent / "kaggle"
    if local.exists():
        return [str(local)]
    found = shutil.which("kaggle")
    if found:
        return [found]
    return [sys.executable, "-c", "from kaggle.cli import main; main()"]


def run_kaggle(args: list[str], timeout: int = 300) -> tuple[bool, str]:
    env = os.environ.copy()
    env["KAGGLE_USERNAME"] = secret("KAGGLE_USERNAME")
    env["KAGGLE_KEY"] = secret("KAGGLE_KEY")
    try:
        p = subprocess.run(kaggle_cmd() + args, env=env, capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        return False, str(e)
    return p.returncode == 0, (p.stdout or "") + (p.stderr or "")


def parse_status(text: str) -> str:
    t = text.lower()
    for key, name in (("complete", "COMPLETE"), ("error", "ERROR"), ("cancel", "CANCELED"),
                      ("running", "RUNNING"), ("queued", "QUEUED")):
        if key in t:
            return name
    return "UNKNOWN"


def push_kernel(notebook: dict, slug: str) -> tuple[bool, str]:
    d = Path(tempfile.mkdtemp(prefix="autodrama_"))
    (d / "notebook.ipynb").write_text(json.dumps(notebook))
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{secret('KAGGLE_USERNAME')}/{slug}",
        "title": slug,
        "code_file": "notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }, indent=2))
    ok, out = run_kaggle(["kernels", "push", "-p", str(d)])
    return ok and "successfully pushed" in out.lower(), out.strip()


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
def prep_reference(file) -> str:
    img = Image.open(file).convert("RGB")
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def parse_dialogue(text: str) -> list[dict]:
    out = []
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        sp, ln = (raw.split(":", 1) + [""])[:2] if ":" in raw else ("Narrator", raw)
        out.append({"speaker": sp.strip() or "Narrator", "line": ln.strip()})
    return out


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "episode"


def fmt_elapsed(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}h {sec % 3600 // 60}m" if sec >= 3600 else f"{sec // 60}m {sec % 60}s"


# ---------------------------------------------------------------------------------------
# Polling
# ---------------------------------------------------------------------------------------
def poll_once(run: dict):
    ok, out = run_kaggle(["kernels", "status", run["ref"]], timeout=60)
    run["last_checked"] = time.time()
    run["status"] = parse_status(out) if ok else "UNKNOWN"
    elapsed = time.time() - run["started"]
    if run["status"] not in ("COMPLETE", "ERROR", "CANCELED") or elapsed < STALE_GRACE_SECONDS:
        return

    d = Path(tempfile.mkdtemp(prefix="autodrama_out_"))
    run_kaggle(["kernels", "output", run["ref"], "-p", str(d)], timeout=900)
    result = None
    if (d / "result.json").exists():
        try:
            result = json.loads((d / "result.json").read_text())
        except Exception:
            pass
    logs = list(d.glob("*.log"))
    if logs:
        run["log"] = logs[0].read_text(errors="ignore")[-6000:]

    fresh = result and (run.get("run_id") is None or result.get("run_id") == run["run_id"])
    if fresh:
        run["result"], run["done"] = result, True
        if result.get("status") == "complete":
            run["files"] = {n: (d / n).read_bytes() for n in ("final_episode.mp4", "captions.srt", "thumbnail.jpg", "scenes.json")
                            if (d / n).exists()}
        return
    run["fetch_attempts"] = run.get("fetch_attempts", 0) + 1
    if run["status"] != "COMPLETE" or run["fetch_attempts"] >= 3:
        run["done"] = True
        run["result"] = {"status": "error", "error": f"Kernel ended with status {run['status']} and no matching result.json."}


def render_monitor(run: dict):
    st.subheader("🚀 Run monitor")
    c1, c2, c3 = st.columns(3)
    c1.metric("Kaggle status", run.get("status", "…"))
    c2.metric("Elapsed", fmt_elapsed(time.time() - run["started"]))
    c3.metric("Kernel", run["ref"])
    st.caption(f"Run ID `{run.get('run_id')}` · checked every {POLL_SECONDS}s")

    res = run.get("result")
    if run.get("done") and res:
        if res.get("status") == "complete":
            st.success(f"Episode ready · {res.get('duration_sec')}s · {res.get('scenes')} scenes · "
                       f"{res.get('resolution')} · {res.get('size_mb')} MB")
            files = run.get("files", {})
            if "final_episode.mp4" in files:
                st.video(files["final_episode.mp4"])
                cols = st.columns(4)
                cols[0].download_button("⬇ final_episode.mp4", files["final_episode.mp4"], "final_episode.mp4", "video/mp4")
                if "captions.srt" in files:
                    cols[1].download_button("⬇ captions.srt", files["captions.srt"], "captions.srt")
                if "thumbnail.jpg" in files:
                    cols[2].download_button("⬇ thumbnail.jpg", files["thumbnail.jpg"], "thumbnail.jpg", "image/jpeg")
                if "scenes.json" in files:
                    cols[3].download_button("⬇ scenes.json", files["scenes.json"], "scenes.json")
            else:
                st.warning("The run finished but the video file could not be downloaded. Open the notebook's Output tab on Kaggle.")
            if not res.get("captions_burned"):
                st.caption("Captions were not burned into this video (none detected, or captions are off).")
        else:
            st.error(f"Run failed: {res.get('error', 'unknown error')}")
            if res.get("trace"):
                with st.expander("Traceback"):
                    st.code(res["trace"])
        if run.get("log"):
            with st.expander("Kaggle log (tail)"):
                st.code(run["log"])
        if st.button("Clear run"):
            st.session_state.pop("run")
            st.rerun()
    else:
        b1, b2 = st.columns(2)
        if b1.button("Check now"):
            run["last_checked"] = 0
            st.rerun()
        if b2.button("Stop watching"):
            st.session_state.pop("run")
            st.rerun()
        st.info("Rendering on Kaggle. This page refreshes itself; you can leave it open. "
                "(Stopping the watch does not stop the Kaggle run.)")


# =======================================================================================
# UI
# =======================================================================================
st.title("🎬 AutoDrama Studio")
st.caption("Story idea → Gemini shot list → LTX-2.5 on Kaggle (video + audio) → stitched episode back here")

monitor = st.container()
ss = st.session_state
ss.setdefault("ver", 0)

with st.sidebar:
    st.header("Settings")
    missing = [k for k in ("GEMINI_API_KEY", "KAGGLE_USERNAME", "KAGGLE_KEY") if not secret(k)]
    if missing:
        st.error("Missing secrets: " + ", ".join(missing))
    gemini_model = st.text_input("Gemini model", "gemini-2.5-flash")

    st.subheader("LTX-2.5 render")
    resolution = st.selectbox("Resolution", RESOLUTIONS, index=1, help="480p + 5 s is the sweet spot on a T4.")
    aspect = st.selectbox("Aspect ratio", ASPECTS, index=0,
                          help="Image-to-video clips follow the start image's own aspect ratio.")
    steps = st.slider("Denoising steps", 4, 8, 8)
    seed = st.number_input("Seed (-1 = random)", -1, 2**31 - 1, -1)
    style = st.text_input("Style suffix (added to every prompt)", "Cinematic, soft natural lighting, film grain.")
    hard_cut_start = st.radio("On a hard cut, start from", ["reference", "text"], format_func=lambda x: {
        "reference": "the character reference image", "text": "text only (new location)"}[x])

    st.subheader("Stitching")
    crossfade = st.slider("Crossfade between scenes (s)", 0.0, 1.0, 0.0, 0.1,
                          help="0 = straight cuts (best when scenes chain from the last frame).")
    fade = st.slider("Fade in / out of the episode (s)", 0.0, 2.0, 0.5, 0.1)
    loudnorm = st.checkbox("Match loudness across scenes", True)
    captions = st.checkbox("Burn captions (faster-whisper)", True)
    whisper_model = st.selectbox("Whisper model", ["tiny", "base", "small", "medium"], index=2)

    st.subheader("Kaggle")
    slug = st.text_input("Kernel slug", "autodrama-ltx-runner")
    with st.expander("Reattach to a run"):
        ref_in = st.text_input("user/kernel-slug", f"{secret('KAGGLE_USERNAME')}/{slugify(slug)}")
        if st.button("Watch this kernel"):
            ss.run = {"run_id": None, "ref": ref_in, "started": time.time() - STALE_GRACE_SECONDS - 1,
                      "last_checked": 0, "status": "…", "done": False}
            st.rerun()

# ---- 1 · Story ----
st.header("1 · Story")
col_a, col_b = st.columns([3, 1])
idea = col_a.text_area("Story idea or episode outline", height=150,
                       placeholder="A lighthouse keeper discovers the light has been signalling someone for years…")
with col_b:
    n_scenes = st.slider("Scenes", 2, 12, 5)
    genre = st.text_input("Genre / tone", "Mystery drama, moody")

if st.button("✨ Generate shot list with Gemini", type="primary", disabled=not idea.strip() or not secret("GEMINI_API_KEY")):
    with st.spinner("Gemini is storyboarding…"):
        try:
            ss.shot = generate_shot_list(idea.strip(), n_scenes, genre, gemini_model)
            ss.ver += 1
        except Exception as e:
            st.error(f"Gemini request failed: {e}")

# ---- 2 · Character reference ----
st.header("2 · Character reference (optional)")
ref_file = st.file_uploader("Scene 1 starts from this image (image-to-video). Leave empty for text-to-video.",
                            type=["png", "jpg", "jpeg", "webp"])
if ref_file:
    st.image(ref_file, width=220)

# ---- 3 · Shot list ----
shot = ss.get("shot")
if shot:
    st.header("3 · Shot list (editable)")
    v = ss.ver
    shot["episode_title"] = st.text_input("Episode title", shot["episode_title"], key=f"{v}_title")
    shot["character_description"] = st.text_area("Character look + voice (prepended to every scene)",
                                                 shot["character_description"], key=f"{v}_char", height=70)
    for i, sc in enumerate(shot["scenes"]):
        with st.expander(f"Scene {i + 1}: {sc['title']} · {sc['duration_sec']}s", expanded=(i == 0)):
            l, r = st.columns(2)
            sc["visual_prompt"] = l.text_area("Visual prompt", sc["visual_prompt"], key=f"{v}_vp{i}", height=130)
            sc["camera"] = r.text_input("Camera", sc["camera"], key=f"{v}_cam{i}")
            sc["duration_sec"] = r.select_slider("Duration (s)", [2, 3, 5, 8, 10], sc["duration_sec"], key=f"{v}_dur{i}")
            sc["continues_from_previous"] = r.checkbox("Continue from previous scene's last frame",
                                                       sc["continues_from_previous"] and i > 0,
                                                       key=f"{v}_cont{i}", disabled=(i == 0))
            dtxt = "\n".join(f"{d['speaker']}: {d['line']}" for d in sc["dialogue"])
            sc["dialogue"] = parse_dialogue(l.text_area("Dialogue (one `Speaker: line` per row, spoken by LTX)", dtxt, key=f"{v}_dlg{i}"))
            cues = r.text_area("Sound cues (one per row)", "\n".join(sc["sound_cues"]), key=f"{v}_snd{i}")
            sc["sound_cues"] = [c.strip() for c in cues.splitlines() if c.strip()]
        words = sum(len(d["line"].split()) for d in sc["dialogue"])
        if words > 2.8 * sc["duration_sec"]:
            st.caption(f"⚠ Scene {i + 1}: {words} words may not fit in {sc['duration_sec']}s of speech.")

    with st.expander("Raw JSON (scenes.json)"):
        st.json(shot)

    # ---- 4 · Render ----
    st.header("4 · Render")
    problems = []
    if missing:
        problems.append("Add the missing secrets.")
    if ss.get("run") and not ss["run"].get("done"):
        problems.append("A run is already in progress.")
    for p in problems:
        st.warning(p)

    def make_payload(run_id: str, with_image: bool) -> dict:
        return {
            "run_id": run_id,
            "character_image_b64": prep_reference(ref_file) if (ref_file and with_image) else "",
            "scenes": shot["scenes"],
            "config": {
                "resolution": resolution, "aspect": aspect, "steps": int(steps), "seed": int(seed),
                "character_description": shot["character_description"], "style": style,
                "hard_cut_start": hard_cut_start, "captions": captions, "whisper_model": whisper_model,
                "crossfade": float(crossfade), "fade": float(fade), "loudnorm": loudnorm,
            },
        }

    if st.button("🚀 Push to Kaggle and render", type="primary", disabled=bool(problems)):
        run_id = uuid.uuid4().hex[:10]
        try:
            nb = build_notebook(make_payload(run_id, True))
        except Exception as e:
            st.error(f"Could not build the notebook: {e}")
            st.stop()
        with st.spinner("Pushing notebook to Kaggle…"):
            ok, out = push_kernel(nb, slugify(slug))
        if ok:
            ss.run = {"run_id": run_id, "ref": f"{secret('KAGGLE_USERNAME')}/{slugify(slug)}",
                      "started": time.time(), "last_checked": 0, "status": "QUEUED", "done": False}
            st.rerun()
        else:
            st.error("Kaggle push failed:")
            st.code(out)

    with st.expander("Download the generated notebook (debug)"):
        st.download_button("notebook.ipynb", json.dumps(build_notebook(make_payload("debug", False))), file_name="notebook.ipynb")

# ---- Monitor (rendered into the container at the top) ----
run = ss.get("run")
if run:
    if not run.get("done") and time.time() - run.get("last_checked", 0) >= POLL_SECONDS:
        with monitor:
            with st.spinner("Checking Kaggle…"):
                poll_once(run)
    with monitor:
        render_monitor(run)
        st.divider()
    if not run.get("done"):
        time.sleep(POLL_SECONDS)
        st.rerun()
