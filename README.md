# AI-Powered Wireless Signal Quality Predictor (NVIDIA Sionna + FastAPI + React)

A full-stack 5G/6G wireless link-quality prediction dashboard that bridges **NVIDIA Sionna** link-level channel simulation concepts with **Scikit-Learn** machine learning, served via **FastAPI** and visualized in **React**.

---

## Project Overview

Wireless network engineers and IoT architects need fast estimates of how physical channel conditions—distance from a base station, RF interference, and carrier frequency band (`sub-6GHz` vs. `mmWave`)—impact link quality.

Instead of running a heavy GPU ray-tracing or 3GPP channel simulation for every single query, this project:
1. **Simulates wireless channel data** (`backend/data_generation.py` and `backend/sionna_data_generation.py`) using log-distance path loss, frequency-dependent attenuation, interference penalties, and shadow fading—structured around NVIDIA Sionna's 3GPP TR 38.901 workflow.
2. **Trains a Random Forest Regressor** (`backend/model_training.py`) on the simulated dataset and evaluates it with $R^2$ and MAE.
3. **Serves real-time predictions** (`backend/main.py`) through a FastAPI REST API with Pydantic validation and Swagger docs (`/docs`).
4. **Visualizes signal quality & attenuation curves** (`frontend/`) in a responsive React + Recharts dashboard.

---

## Monorepo Structure

```text
.
├── backend/
│   ├── data_generation.py          # Fast synthetic channel dataset generator
│   ├── sionna_data_generation.py   # REAL NVIDIA Sionna 3GPP TR 38.901 UMi simulation
│   ├── model_training.py           # Scikit-learn RandomForest training & evaluation
│   ├── main.py                     # FastAPI app (/predict, /health, /docs)
│   └── requirements.txt            # Python dependencies
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx          # Dashboard UI + Recharts distance attenuation chart
│       ├── index.css        # Clean responsive styling
│       └── main.jsx
└── README.md
```

---

## How NVIDIA Sionna & ML Are Used

1. **Channel Simulation (Two Options — Same Output Schema)**:
   - **Option A — Real NVIDIA Sionna Simulation (`backend/sionna_data_generation.py`)**:
     - Uses PyTorch-based `sionna.phy.channel.tr38901` (`UMi` Urban Microcell + `PanelArray` omni single-polarization baseline) at `3.5 GHz` (`sub-6GHz`) and `28 GHz` (`mmWave`).
     - Places the base station at `[0, 0, 10]` m and samples user terminals from `10 m` to `800 m` at `1.5 m` height (narrowed to match the UMi scenario's realistic microcell range — distances beyond ~1 km produced path losses too severe for a microcell model to be meaningful), computes linear path gain $|h|^2$ from the Channel Impulse Response (`a, tau`), converts to SNR (`30 dBm` Tx power, `20 MHz` bandwidth, `7 dB` noise figure), derives SINR with an interference penalty, and maps SINR to a `0–100` `signal_quality` score via a smooth sigmoid.
     - Auto-detects CUDA GPU (falls back to CPU with a warning) and processes in mini-batches (default `50` at a time, `400` total samples) to fit comfortably within 6 GB VRAM (e.g., RTX 3050).
   - **Option B — Fast Synthetic Physics Generator (`backend/data_generation.py`, default)**:
     - Generates 3,000 samples instantaneously without GPU/Sionna dependencies using log-distance path loss, frequency-dependent attenuation, interference penalties, and log-normal shadow fading.
   - Both scripts write `wireless_channel_data.csv` with the exact same feature/target columns (`distance_from_tower`, `interference_level`, `frequency_band`, `signal_quality`), so `model_training.py` and `main.py` work seamlessly with either one.

2. **ML Pipeline (`backend/model_training.py`)**:
   - Uses a `scikit-learn` `Pipeline` combining `ColumnTransformer` (`OneHotEncoder` for `frequency_band`) and `RandomForestRegressor`.
   - Evaluates on a 20% test split (`R²` and `MAE`) and saves the trained model to `model.joblib` and metrics to `model_metrics.json`.

   > **Note on model performance:** Training on the real Sionna-simulated dataset (vs. the synthetic generator) naturally yields a somewhat lower R² (~0.77 vs. ~0.93), since real 3GPP channel simulation includes genuine shadow fading and multipath randomness that a deterministic formula does not — the model is learning actual physical variability rather than a clean formula, which is expected and realistic.

---

## Setup & Running Locally

### 1. Backend (FastAPI + ML)

```bash
cd backend

# Create and activate a virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Step 1: Generate the wireless dataset (choose ONE):
# Option A — Real NVIDIA Sionna 3GPP TR 38.901 UMi simulation (GPU recommended):
python sionna_data_generation.py --num-samples 400 --batch-size 50
# Option B — Fast synthetic physics-based generator (default):
# python data_generation.py

# Step 2: Train and evaluate the ML model
python model_training.py

# Step 3: Start the FastAPI server
uvicorn main:app --reload --port 8000
```

- **Swagger API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health Check**: [http://localhost:8000/health](http://localhost:8000/health)

> **Note:** If you start `uvicorn main:app --reload` before running `model_training.py`, the FastAPI startup lifespan hook will automatically generate the dataset and train `model.joblib` on first boot.

### 2. Frontend (React + Vite)

Open a second terminal:

```bash
cd frontend

# Install Node dependencies
npm install

# Start the Vite development server
npm run dev
```

Open [http://localhost:5173](http://localhost:5173) in your browser.

---

## API Reference

### `POST /predict`
Request body:
```json
{
  "distance_from_tower": 450,
  "interference_level": 0.25,
  "frequency_band": "sub-6GHz"
}
```

Response:
```json
{
  "signal_quality": 78.42,
  "quality_label": "Excellent",
  "color_indicator": "green",
  "estimated_snr_db": 25.29
}
```

### `GET /health`
Returns service status, whether `model.joblib` is loaded, and training evaluation metrics (`r2_score`, `mae`).