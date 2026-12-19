# VoxSense

**AI That Listens Beyond Words.**

VoxSense is a speech emotion recognition web application. It serves the trained CNN + BiLSTM ensemble exported by the supplied notebook through FastAPI, with a responsive vanilla HTML/CSS/JavaScript frontend.

## Project structure

```text
VoxSense/
├── frontend/
│   ├── index.html
│   ├── css/style.css
│   ├── js/app.js
│   └── assets/
├── backend/
│   ├── app.py
│   ├── model.py
│   ├── audio_processing.py
│   └── .env.example
├── requirements.txt
├── README.md
└── .gitignore
```

## Notebook-matched inference

The backend reads `model_config.json` from the Hugging Face model repository and uses its exported normalization statistics, selected checkpoint filenames, class order, and architecture parameters. The checkpoints are downloaded/cached at application startup and loaded into memory once per API process.

The audio preprocessing follows the notebook:

- Librosa mono load at 22,050 Hz
- Silence trimming with `top_db=30`
- Pad/truncate to 77,175 samples (3.5 seconds)
- 64-band Mel spectrogram, `n_fft=1024`, `hop_length=256`, `power=2.0`
- Relative Log-Mel (`ref=np.max`), first-order Delta, absolute-level Log-Mel (`ref=1.0`, floor -80 dB)
- Channel order: relative Log-Mel, Delta, absolute-level Log-Mel
- Per-channel normalization using `feature_mean` and `feature_std` in the artifact config

No training, weight changes, training augmentation, or inference-time SpecAugment are performed.

**Artifact requirement:** the Hugging Face repository must contain `model_config.json` and every checkpoint listed in its `model_files` array. The backend intentionally fails at startup if the repository/config/checkpoints are incomplete or inconsistent. It does not guess checkpoint names or normalization values.

## Requirements

- Python 3.10 or 3.11 recommended
- FFmpeg installed and available on PATH for broad audio decoder support (especially MP3/M4A/OGG)
- Internet access on first backend startup to download the Hugging Face artifacts
- The model repository must be public, or a Hugging Face read token must be configured on the backend

## Local setup — Windows PowerShell

From the `VoxSense` directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item backend\.env.example backend\.env
```

Edit `backend\.env` if needed. The supplied model repository is configured as the default. For a private repository, set `HF_TOKEN` in the backend environment only. Never put this token in frontend JavaScript or commit `.env`.

Install FFmpeg if it is not already installed, then confirm:

```powershell
ffmpeg -version
```

Run the API:

```powershell
cd backend
# Set environment variables from backend\.env in your terminal or use python-dotenv.
$env:HF_MODEL_REPO="husseinNaem1/ser_model_artifacts"
$env:CORS_ORIGINS="http://localhost:5500,http://127.0.0.1:5500"
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000/docs` to inspect the API. Check `http://127.0.0.1:8000/ready` after startup; it should report the loaded ensemble count and device.

In a second terminal, from the project root, serve the frontend:

```powershell
py -m http.server 5500 --directory frontend
```

Open `http://127.0.0.1:5500`.

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd backend
export HF_MODEL_REPO="husseinNaem1/ser_model_artifacts"
export CORS_ORIGINS="http://localhost:5500,http://127.0.0.1:5500"
uvicorn app:app --host 0.0.0.0 --port 8000
```

Serve the frontend from another terminal:

```bash
python -m http.server 5500 --directory frontend
```

## Environment variables

| Variable | Purpose | Default |
|---|---|---|
| `HF_MODEL_REPO` | Hugging Face model repository | `husseinNaem1/ser_model_artifacts` |
| `HF_REVISION` | Model repository revision | `main` |
| `HF_TOKEN` | Optional read token for private repository | empty |
| `HF_CACHE_DIR` | Hugging Face cache location | `~/.cache/huggingface` |
| `CORS_ORIGINS` | Allowed browser origins, comma-separated | localhost frontend |
| `MAX_UPLOAD_MB` | Maximum uploaded audio size | `30` |

The backend loads `backend/.env` automatically through `python-dotenv`. Shell environment variables still override values from the file.

## API

### `POST /predict`

Multipart form field: `file`

Example:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@sample.wav"
```

Response:

```json
{
  "emotion": "Happy",
  "score": 0.71,
  "scores": {
    "Neutral": 0.02,
    "Calm": 0.04,
    "Happy": 0.71,
    "Sad": 0.03,
    "Angry": 0.08,
    "Fearful": 0.04,
    "Disgust": 0.02,
    "Surprised": 0.06
  },
  "score_note": "Scores are averaged softmax outputs from the selected ensemble. They are model scores, not calibrated probabilities of correctness."
}
```

The values above illustrate the response schema only; they are not a real prediction.

Other endpoints:
- `GET /health` — process health
- `GET /ready` — model readiness and ensemble details

Accepted file extensions are `.wav`, `.mp3`, `.flac`, `.ogg`, and `.m4a`. Actual decoding depends on the installed Librosa/SoundFile/FFmpeg decoder stack. The API rejects empty files and files larger than `MAX_UPLOAD_MB`. Uploaded audio is written to a temporary file only for decoding and deleted after the request.

## Deployment

Deploy the backend and frontend separately.

1. Deploy the FastAPI backend on a Python host with enough RAM for PyTorch and the selected ensemble. A GPU is optional; CPU inference is supported.
2. Configure `HF_MODEL_REPO`, optional `HF_TOKEN`, `HF_REVISION`, `HF_CACHE_DIR`, `MAX_UPLOAD_MB`, and the exact production `CORS_ORIGINS`.
3. Use a persistent cache volume if your host is ephemeral, so the Hub artifacts do not need to be downloaded again after every instance replacement.
4. Start the backend with a production ASGI command, for example:

   ```bash
   uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
   ```

   Start with one worker: each worker loads its own model ensemble into memory. Increase workers only after measuring available RAM/VRAM and concurrency needs.

5. Host `frontend/` on any static hosting provider. Set the API base URL before `app.js` loads by adding this to `index.html`:

   ```html
   <script>window.VOXSENSE_API_URL = "https://your-api-domain.example";</script>
   <script src="js/app.js"></script>
   ```

6. Enable HTTPS for both frontend and API. Restrict CORS to the frontend's production origin.

Do not expose `HF_TOKEN` in the browser. Do not commit uploaded recordings, `.env` files, or model artifacts into the source repository.

## Important interpretation limits

- Softmax outputs are model scores, not calibrated probabilities that the prediction is correct.
- The notebook's evaluation uses actor-independent RAVDESS splits. Its test actors are held-out RAVDESS actors, not a separate external dataset.
- Speech emotion labels are model predictions and should not be treated as definitive statements about a speaker's internal emotional state.
- This project classifies the eight RAVDESS emotion categories; it is not speech-to-text or sentiment analysis.

## Before production

- Verify that the Hugging Face repository contains the exact notebook-exported `model_config.json` and selected `.pth` files.
- Compare standalone backend predictions with `predict_emotion()` in the notebook on the same WAV recordings. Small numerical differences may arise from library versions; preprocessing and class order should remain identical.
- Test a WAV, a different input sample rate, a short clip, a long clip, and an invalid/empty upload.
- Pin the exact tested PyTorch/Librosa versions for a reproducible deployment.
- Review the dataset and model licensing/usage terms before commercial deployment.
