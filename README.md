# metaBot

metaBot reads Meta Ads results into its own database and answers questions about those saved figures. It can also scan a video creative and discuss the saved scan. Nothing is changed in the ad account.

The app is a FastAPI backend and a React frontend built with Vite. The API serves the built frontend. PostgreSQL is optional; a new install uses SQLite.

## What the Bot answers

Meta Ads questions are calculated in code from synced data. They do not use a language model. Examples:

- `how are we doing this week`, `why did cost per lead change`
- `compare campaigns`, `worst ads last 14 days`, `compare accounts`
- a campaign or ad name
- `leads by age and gender`, `Instagram vs Facebook`, `which device`, `which region`
- `video retention`, `show the funnel`, `image vs video`, `fatigue`, `where should we shift budget`
- `daily report`, `weekly report`, `monthly report`, `report FZ-0001`
- `sync`, `scan folders`
- `save idea: ...` adds an item to the Dashboard

Video questions use a scan that is already saved. Asking about a video does not scan it again. Groq writes that reply from the saved transcript, speech analysis, and visual observations. Groq receives text only. Video files and images are not sent to Groq.

## Pages

Sign in with `ADMIN_PASSWORD`. The three pages are:

- **Bot** (`/`) answers Meta Ads questions and questions about a saved video scan.
- **Dashboard** (`/dashboard`) charts the synced Meta figures: overview, audience, placements, devices, funnel, video, and creatives.
- **Config** (`/config`) connects Meta, chooses accounts, uploads creative files, and shows scan status.

Config keeps folder and scan controls. **Discuss** on a completed video opens the Bot with that video. Image creative analysis is not implemented.

## Video scan

A scan runs in the worker in this order:

1. Faster-Whisper transcribes the audio on this machine. The selected model downloads to `models\` the first time. The default model is `small`. Config can switch it to `tiny`, `base`, `medium`, `large-v3`, or `large-v3-turbo`.
2. TwelveLabs records timestamped visual observations.
3. Groq writes a text-only report from the saved transcript, those observations, and the video metadata. It does not receive the video or extracted frames.

The worker stores the TwelveLabs submission before upload and stores the returned task id before polling. After a restart it polls a known id instead of submitting the video again. If a provider accepted a request but the id was not saved, that stage stays uncertain and is not submitted again automatically.

Older Gemini results may still be stored. A new scan does not call Gemini and does not use those older results as visual evidence.

## Setup

From the project root:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python -m scripts.init_env
```

`scripts.init_env` creates `.env` from `.env.example` and generates `ADMIN_PASSWORD` and `SECRET_KEY`. It does not replace an existing `.env`. Fill `GROQ_API_KEY` and `TWELVELABS_API_KEY` before scanning or discussing videos. Meta fields can stay in `.env` or be entered on Config.

Install the frontend once:

```powershell
cd frontend
npm install
```

## Run

Normal local start, from the project root:

```powershell
powershell -ExecutionPolicy Bypass -File start.ps1
```

That builds the frontend, runs `alembic upgrade head`, starts one worker, and serves http://127.0.0.1:8000. It stops a previous worker started the same way. It does not stop an API process that is already listening.

For development, use three terminals and run the commands from `backend` except the frontend command:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 5
.\.venv\Scripts\python.exe -m app.worker
```

```powershell
cd frontend
npm run dev
```

The Vite dev server is http://127.0.0.1:5173. Run one API process and one worker. They share `storage\` and `creatives\`.

## Connect Meta

In Meta Business Settings, create a system user, assign the ad account, app, and Page, and create a token with `ads_read`, `pages_show_list`, `pages_read_engagement`, and `instagram_basic`. On Config, test the connection, save, tick the account, and choose **Sync now**. A Page token cannot read ads.

`META_GRAPH_VERSION` defaults to `v26.0`. `META_AD_ACCOUNT_ID` selects the preferred account during sync.

Creative files live under `creatives\`. **Config > New creative** creates a folder such as `creatives\FZ-0001`. Put the code in the Meta ad name (`..._FZ-0001`). For an ad that is already posted, the folder name can be that ad's numeric id. An automatic report is written after the ad reaches the saved impression minimum, then on the weekly schedule when that schedule is on.

## Tests

From `backend`:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Tests use a temporary SQLite file and blank provider keys. They do not call Groq, TwelveLabs, Gemini, or Whisper.

Schema changes belong in `backend/app/models.py`. From `backend`, create and apply a migration with:

```powershell
.\.venv\Scripts\python.exe -m alembic revision --autogenerate -m "describe the change"
.\.venv\Scripts\python.exe -m alembic upgrade head
```

## Not built

LinkedIn, Google Drive or other cloud storage, email or Slack notifications, music and voice-tone analysis, and image creative analysis.

This is a local app. Put it behind HTTPS and an access control before exposing it.
