import os
from fastapi import FastAPI
VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000")
MODEL_NAME = os.getenv("MODEL_NAME", "mlx-community/Qwen2.5-0.5B-Instruct-4bit")
app = FastAPI(title="vLLM Chat Demo")

@app.get("/health")
def health():
    return {"status": "ok"}