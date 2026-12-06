# 🎙 Voice Cloner

Desktop app (Python + PySide6) to **train a voice model on your own voice** and then use it to
**speak typed text (English & বাংলা)** or **convert your recorded voice** into the model's voice.
Engine: RVC v2 (via [Applio](https://github.com/IAHispano/Applio), MIT), CPU-only.

## Install (once)
```bash
sudo apt install ffmpeg git libportaudio2      # if not installed already
./setup.sh                                      # ~2–3 GB download: CPU PyTorch + base models
```
`setup.sh` installs `uv`, clones Applio 3.7.2 into `third_party/`, creates a Python 3.12 venv in
`.venv/` and downloads the pretrained RVC base models.

## Run
```bash
./run.sh
```

## Page 1 — Train
1. Type a **model name** (letters, numbers, `_`, `-`).
2. Add voice samples: **● Record voice** (click again to stop) or **📂 Upload audio / video**
   (wav, mp3, m4a, flac, ogg, mp4, mkv, mov, webm … — for videos only the audio is used).
   Aim for **10–30 minutes** of clean speech.
3. Choose epochs (100 is a good start), batch size, etc.
4. **🚀 Start training** → preprocess → feature extraction → training → index → packaging.
   On CPU each epoch takes minutes; **■ Stop** at any time and **⏯ Resume** later.
5. **📤 Export .vcm** saves a portable model file; **📥 Import .vcm** installs one.

## Page 2 — Use
* Pick a model (or import a `.vcm`).
* **Text → Voice:** type text, choose English or Bangla, choose engine
  (*Offline – Meta MMS* or *Online – Edge neural*, better quality), press **Generate**.
* **Voice → Voice:** record or upload audio, press **Convert**.
* *Auto-match pitch* shifts the input to the model's natural pitch; untick it to set semitones manually.
  *Voice similarity* (index rate) higher = closer timbre, lower = fewer artifacts.

Results are saved in `data/outputs/`.

## The .vcm model file
A zip containing `model.pth` (RVC weights), `model.index` (retrieval index) and `meta.json`
(name, epochs, voice pitch, sample rate …).

## Folders
| Path | Contents |
|---|---|
| `data/datasets/<name>/` | your recordings / imported clips |
| `data/training/<name>/` | training checkpoints (needed for Resume) |
| `data/models/<name>/` | finished, installed models |
| `data/outputs/` | generated audio |

## Tests
```bash
.venv/bin/python -m pytest -q
```

⚠ Only clone your own voice, or a voice whose owner has given permission.
