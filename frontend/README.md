# Maritime Freight AI web client

This is the active React/Vite client for the Flask API in the repository root. Forecasting, signals, vessel/port screening, and cost calculations are provided by the Python backend.

## Run locally

Start the API from the repository root in one terminal:

```bash
python api.py
```

In another terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open the Vite URL (normally `http://localhost:5173`). Requests to `/api` are proxied to `http://127.0.0.1:5000`. If the API uses a different port, set `API_PROXY_TARGET`, for example:

```bash
API_PROXY_TARGET=http://127.0.0.1:5001 npm run dev
```

## Build

```bash
npm run build
```

Vite writes the production client to `dist/`. The Flask API serves those built assets when `dist/index.html` is present. The root-level React files are a separate mock-data prototype; they are not part of this application.
