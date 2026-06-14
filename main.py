from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
import requests
import edge_tts
import uuid
import os

app = FastAPI()

WHISPER_KEY = os.getenv("GROQ_WHISPER_KEY")
LLM_KEY = os.getenv("GROQ_LLM_KEY")

WHISPER_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


@app.get("/")
def root():
    return {"status": "online"}


@app.post("/voice")
async def voice(file: UploadFile = File(...)):

    audio_bytes = await file.read()

    # ---------------------------
    # Whisper Large V3
    # ---------------------------

    whisper = requests.post(
        WHISPER_URL,
        headers={
            "Authorization": f"Bearer {WHISPER_KEY}"
        },
        files={
            "file": ("audio.wav", audio_bytes, "audio/wav")
        },
        data={
            "model": "whisper-large-v3"
        },
        timeout=30
    )

    whisper.raise_for_status()

    transcript = whisper.json()["text"]

    print("User:", transcript)

    # ---------------------------
    # Llama 4 Scout
    # ---------------------------

    llm = requests.post(
        CHAT_URL,
        headers={
            "Authorization": f"Bearer {LLM_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful robot assistant."
                },
                {
                    "role": "user",
                    "content": transcript
                }
            ]
        },
        timeout=30
    )

    llm.raise_for_status()

    reply = llm.json()["choices"][0]["message"]["content"]

    print("Assistant:", reply)

    # ---------------------------
    # Edge TTS
    # ---------------------------

    filename = f"/tmp/{uuid.uuid4()}.mp3"

    communicate = edge_tts.Communicate(
        reply,
        voice="en-US-AriaNeural"
    )

    await communicate.save(filename)

    return FileResponse(
        filename,
        media_type="audio/mpeg",
        filename="response.mp3"
    )
