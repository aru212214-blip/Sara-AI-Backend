

import os
import uuid
import sqlite3
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import AsyncOpenAI

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

if not API_KEY:
    raise RuntimeError("OpenAI API key missing")

client = AsyncOpenAI(api_key=API_KEY)
DB = "sara_memory.db"

def init_db():
    with sqlite3.connect(DB) as con:
        con.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT,
            role TEXT,
            content TEXT
        )
        """)

@asynccontextmanager
async def lifespan(app):
    init_db()
    yield

app = FastAPI(title="Sara AI", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://aru212214-blip.github.io"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    chat_id: str | None = None

@app.get("/")
def home():
    return {"status": "online", "app": "Sara AI"}

@app.post("/chat")
async def chat(data: ChatRequest):
    chat_id = data.chat_id or str(uuid.uuid4())

    try:
        with sqlite3.connect(DB) as con:
            rows = con.execute(
                "SELECT role, content FROM messages WHERE chat_id=? ORDER BY id DESC LIMIT 20",
                (chat_id,)
            ).fetchall()

        history = [
            {"role": role, "content": content}
            for role, content in reversed(rows)
        ]

        history.append({"role": "user", "content": data.message})

        response = await client.responses.create(
            model=MODEL,
            instructions=(
                "तुम Sara हो। तुम एक प्यारी, दोस्ताना हिंदी AI assistant हो। "
                "सरल और स्वाभाविक हिंदी में बात करो।"
            ),
            input=history
        )

        reply = response.output_text.strip()

        with sqlite3.connect(DB) as con:
            con.executemany(
                "INSERT INTO messages (chat_id, role, content) VALUES (?, ?, ?)",
                [
                    (chat_id, "user", data.message),
                    (chat_id, "assistant", reply)
                ]
            )

        return {"chat_id": chat_id, "reply": reply}

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Sara AI backend error. Check server logs."
        )
