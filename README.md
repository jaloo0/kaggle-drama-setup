# AutoDrama Studio (`kaggle-drama-setup`)

Streamlit control panel for a two-stage Kaggle pipeline: **FLUX.3 Klein** (reference starting frames) → **LTX-2.5 22B Distilled** (video + synchronized audio in one pass) on **Kaggle GPU T4 x2**.

## Architecture

1. **Story → Style Sheet → Shot List**: Uses Google Gemini (`google-genai`, model selectable in the sidebar between `gemini-3.5`, `gemini-3.6`, `gemini-3.7` and `gemini-3.8`) to write the story, the characters style sheet, the shot list (dialogue, camera cues, sound cues) and one FLUX.3 still prompt per scene.
2. **FLUX.3 Klein Start Frames**: The notebook embeds the exact ComfyUI workflow + FLUX.3 Klein INT8 weights from `jalo1234/flux-3-klein-unlimited`. Before LTX-2.5 loads, it draws a character style-sheet reference (or uses an uploaded character image) and one reference opening frame per scene with reference editing (`<ref_image_0>`). Any pre-generated frames or FLUX weights found under `/kaggle/input` (attached datasets / mounted kernel outputs) are reused first; otherwise the ~11 GB weights are downloaded from Hugging Face. ComfyUI is then stopped so the GPU is free for LTX-2.5.
3. **Remote GPU Render**: `notebook_template.py` splices a headless batch driver into `ltx_base.ipynb` and pushes it to Kaggle with `NvidiaTeslaT4` (`GPU T4 x2`) + Internet enabled. Every LTX-2.5 scene starts from its FLUX.3 starting frame (image-to-video); scenes without one fall back to last-frame chaining / the character reference / text-to-video.
4. **Post-Processing & Delivery**: The Kaggle notebook stitches clips, normalizes loudness, burns captions (`faster-whisper`, with PyAV pinned to `>=14,<19`), and returns `final_episode.mp4`, `captions.srt`, `thumbnail.jpg`, `scenes.json`, `storyboard.jpg` and `style_sheet.json` back to the dashboard.

> **Why the FLUX engine is embedded instead of mounted as a kernel source:** Kaggle only accepts `kernel_sources` that have completed a run with published outputs. `jalo1234/flux-3-klein-unlimited` is an interactive studio kernel that runs forever and publishes no output files, so Kaggle strips it from the metadata ("not a valid kernel sources"). The repository metadata still lists it (it will attach automatically once that kernel has a completed run), and the notebook scans `/kaggle/input` for pre-generated `scene_XX` frames / FLUX weights; otherwise it runs the identical FLUX.3 Klein engine itself.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), select this repository, branch `main`, and main file `app.py` (Python 3.12 recommended).
3. In **App settings → Secrets**, paste the contents of `secrets.toml.example` with your real keys:
   ```toml
   GEMINI_API_KEY  = "your-gemini-key"
   KAGGLE_USERNAME = "your-kaggle-username"
   KAGGLE_KEY      = "your-kaggle-api-key"
   ```
4. Ensure your Kaggle account is **phone-verified** so remote GPU T4 x2 and Internet-enabled notebooks are allowed.

## Save GPU Hours (Avoid Re-Downloading ~40 GB Every Run)

Batch runs via `kaggle kernels push` start in a fresh container where `/kaggle/tmp` is empty. To avoid spending GPU quota re-downloading the 40 GB weights on every request:

1. Upload or save the LTX-2.5 `.safetensors` + Gemma tokenizer files into one or more private **Kaggle Datasets** (you can build them from a **CPU-only** Kaggle notebook with `enable_gpu=False` so it uses **0 GPU quota**).
2. In the Streamlit sidebar under **Kaggle → Cached model datasets**, enter your dataset slug(s), e.g. `username/ltx25-weights-1, username/ltx25-weights-2`.
3. `Step 1` automatically scans `/kaggle/input` and copies any matching weight files to local scratch (`/kaggle/tmp/ltx25_models`) instead of downloading them from Hugging Face (copying, not symlinking, avoids slow/stalling FUSE reads while MMGP loads the model).

## Run Locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
mkdir -p .streamlit
cp secrets.toml.example .streamlit/secrets.toml
# Edit .streamlit/secrets.toml with your keys
streamlit run app.py
```
