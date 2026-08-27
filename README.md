# TIR/RGB — Thermal Satellite Image Enhancement

A prototype web app built for the **ISRO Hackathon** that takes low-resolution Thermal Infrared (TIR) satellite imagery, enhances its resolution, and reconstructs a natural RGB-like visualization — so faint heat signatures become an image you can actually read.
---

## What it does

1. Upload a thermal satellite scan (`.tif`)
2. The backend preprocesses it, runs super-resolution to sharpen detail, then reconstructs an RGB color view from the thermal signal
3. The frontend displays all three: **original**, **enhanced IR**, and **RGB reconstruction** — with a drag-to-compare slider

---

## Tech Stack

| Layer | Tech |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Flask (Python) |
| AI Pipeline | Real-ESRGAN (super-resolution), custom IR→RGB colorization model, OpenCV, Pillow, NumPy |
| Dataset | Landsat 8/9 Collection 2 Level 2 (USGS Earth Explorer) |
| Deployment | Vercel (frontend), Render (backend) |

---

## Project Structure

```
project/
├── frontend/         # Upload UI, results display, comparison slider
├── backend/          # Flask API — POST /upload
├── ai/                # Preprocessing, super-resolution, colorization
├── dataset/
│   ├── raw/           # Downloaded Landsat scenes
│   └── processed/     # Pipeline outputs
├── docs/              # Notes, dataset guide
└── README.md
```

---

## Running Locally

### Frontend
```bash
cd frontend
python -m http.server 8000
```
Open `http://localhost:8000`.

### Backend
```bash
cd backend
pip install -r requirements.txt
python app.py
```
Runs at `http://localhost:5000`. Update `API_BASE` in `frontend/script.js` if the backend runs elsewhere.

### API Contract
```
POST /upload
Content-Type: multipart/form-data
Field: image

Response:
{
  "original": "<url or base64>",
  "enhanced": "<url or base64>",
  "rgb": "<url or base64>"
}
```

---

---

## Team

| Member | Role |
|---|---|
| — | AI Pipeline (dataset, preprocessing, enhancement, colorization) |
| — | Backend (Flask, upload API, AI integration) |
| — | Frontend (upload UI, results page, API integration) |
| — | Integration (GitHub, testing, deployment, docs) |

---

## Git Workflow

```bash
git pull                 # get latest before starting
# work on your own module's files only
git add .
git commit -m "clear message"
git push
```

Built for the **Bharatiya Antariksh Hackathon**, an initiative by ISRO.
