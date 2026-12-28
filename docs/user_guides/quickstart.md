# ASCLEPIA v1.0 Quickstart Guide

## 1. Install
```bash
pip install -r requirements.txt
pip install --no-deps -e .
```

## 2. Run Full Test Suite
```bash
python -m pytest
```

## 3. Run Full Benchmark & Ablation Suite
```bash
python experiments/benchmarks/run_all_benchmarks.py
```

## 4. Start the FastAPI Backend
```bash
uvicorn api.server:app --reload --port 8000
```
Interactive OpenAPI docs: `http://localhost:8000/docs`

## 5. Start the React Research Console
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Requests to `/api/*` proxy automatically to port 8000.

## 6. Run Agentic Research Query via Python
```python
from agents import AsclepiaOrchestrator
report = AsclepiaOrchestrator().run_query("What biological effects might a KRAS variant have?")
print(report["executive_summary"])
```
