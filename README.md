# CMSI-4071_BozovaBriggsGlarosHachRamanathanSassover
Senior Project: **RealEye**, a Chrome extension that helps users spot potentially AI-generated text and images.

> **New to this? Read the [RealEye User's Manual](course-docs/Users_Manual2.pdf).** It walks through installing, starting, stopping, using every feature, troubleshooting and uninstalling, step by step, with screenshots. This README is the short version.

| Folder | What it is | SRS component |
|---|---|---|
| `extension/` | Chrome extension (Manifest V3, React 18 + TypeScript, built with Vite) | Extension Interface + Page Interaction CSCs |
| `server/` | Analysis API (Python + FastAPI) with the text and image models | Server CSC |
| `ml/` | Dataset prep, fine-tuning, evaluation (PyTorch + Hugging Face) | Evaluation CSC |
| `docs/` | `api-contract.md` (extension ↔ server format), `progress.md` (what's built so far) | |
| `course-docs/` | Course documents, including the User's Manual | |

> The server's `/analyze` scores text with the text model, and scores images with the image model and checks them for C2PA Content Credentials. SynthID detection is pending.

---

## Quick start

You need **Git**, **Google Chrome**, **Python 3.12** (https://www.python.org/downloads/) and **Node.js 22 or newer** (https://nodejs.org).

### 1. Get the code

```
git clone https://github.com/taraa-r/CMSI-4071_BozovaBriggsGlarosHachRamanathanSassover.git
cd CMSI-4071_BozovaBriggsGlarosHachRamanathanSassover
```

### 2. Set up the server

**Windows (Command Prompt):**
```
cd server
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**Mac:**
```
cd server
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**Linux:**
```
cd server
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
```

### 3. Build the extension

From the repo root:
```
cd extension
npm install
npm run build
```

### 4. Start the server

From the `server` folder:

- Windows: `.venv\Scripts\python -m uvicorn app.main:app`
- Mac and Linux: `.venv/bin/python -m uvicorn app.main:app`

**The first start takes a few minutes.** The server downloads both models (about 900 MB) from Hugging Face and shows `Waiting for application startup.` until they are loaded. Later starts are quick. Keep the terminal open while you use RealEye.

Check it at http://127.0.0.1:8000/health: `"model_loaded"` and `"image_model_loaded"` should both be `true`.

### 5. Add the extension to Chrome

1. Go to `chrome://extensions` and turn on **Developer mode** (top right).
2. Click **Load unpacked** and select the `extension/dist` folder.
3. Click the puzzle piece in the toolbar and pin **RealEye**.

Open a webpage, click the **R** RealEye button and choose **Screen Scan**.

To stop the server, press **Ctrl + C** in its terminal.

---

For how to use every feature, troubleshooting and uninstalling, see the **[RealEye User's Manual](course-docs/Users_Manual2.pdf)**.

*Parts of this setup and code were written with help from Claude (Anthropic's AI assistant), per the course requirement to acknowledge AI assistance.*
