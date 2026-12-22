
import os
import httpx
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000")
MODEL_NAME = os.getenv("MODEL_NAME", "mlx-community/Qwen2.5-1.5B-Instruct-4bit")

app = FastAPI(title="vLLM Chat Demo")


# Request model
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            r = await client.get(f"{VLLM_URL}/health")
            model_online = r.status_code == 200
    except httpx.RequestError:
        model_online = False

    return {
        "status": "ok",
        "model": MODEL_NAME,
        "model_online": model_online
    }


@app.post("/chat")
async def chat(request: ChatRequest):
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "You are a helpful, accurate assistant. Keep answers short and clear. If you don't know something, say so instead of guessing."},
            {"role": "user", "content": request.message},
        ]
        
    }

    async with httpx.AsyncClient(timeout=60) as client:
        try:
            response = await client.post(
                f"{VLLM_URL}/v1/chat/completions",
                json=payload
            )
        except httpx.RequestError:
            raise HTTPException(
                status_code=503,
                detail="Model server is unavailable"
            )

        if response.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail="Model server returned an error"
            )

        try:
            reply = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError):
            raise HTTPException(
                status_code=502,
                detail="Model server returned an unexpected response"
            )

        return {"reply": reply}