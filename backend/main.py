from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import os
from openai import OpenAI

# Load env
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("OPENAI_API_KEY not found in backend/.env")

client = OpenAI(api_key=API_KEY)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class MusicRequest(BaseModel):
    song: str
    genre: str
    mood: str


@app.post("/analyze")
def analyze_music(data: MusicRequest):
    prompt = f"""
Recommend 8 songs based on:
Song: {data.song}
Genre: {data.genre}
Mood: {data.mood}

Return ONLY in this format:
Song Name - Artist
(one per line)
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )

    text = response.choices[0].message.content

    songs = []
    for line in text.split("\n"):
        line = line.strip("- ").strip()
        if " - " in line:
            title, artist = line.split(" - ", 1)
            songs.append({
                "title": title.strip(),
                "artist": artist.strip()
            })

    return {"recommended_songs": songs}
