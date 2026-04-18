from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import psycopg2
try:
    import whisper
except ImportError:
    whisper = None
from gtts import gTTS
import uuid
import datetime
import re
import os
import io
import aiofiles
import PyPDF2
import sqlite3

# Placeholder imports based on the streamlit code
try:
    from strands import Agent
    from strands.models import BedrockModel
except ImportError:
    # Dummy models for testing without strands module
    print("Warning: strands module not found. Using dummy LLM implementation.")
    class BedrockModel:
        def __init__(self, *args, **kwargs): pass
    class Agent:
        def __init__(self, *args, **kwargs): pass
        def __call__(self, prompt):
            class Response:
                def __init__(self, prompt):
                    if "Ask ONE" in prompt:
                        self.message = {"content": [{"text": "Can you elaborate on your experience with React and state management techniques?"}]}
                    else:
                        self.message = {"content": [{"text": "Good answer! Score: 8/10. Feedback: You covered the basics, but adding examples for Redux vs Context API would have made it stronger."}]}
            return Response(prompt)

app = FastAPI(title="AI Mock Interview API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("audio", exist_ok=True)
app.mount("/audio", StaticFiles(directory="audio"), name="audio")

# =========================
# DB CONNECTION
# =========================
def get_db_connection():
    try:
        return sqlite3.connect("interview_db.sqlite")
    except Exception as e:
        print(f"Warning: Unable to connect to DB - {e}")
        return None

def init_db():
    try:
        conn = sqlite3.connect("interview_db.sqlite")
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS interviews (
                id TEXT PRIMARY KEY,
                user_name TEXT,
                role TEXT,
                skills TEXT,
                question TEXT,
                answer TEXT,
                feedback TEXT,
                score INTEGER,
                audio_path TEXT,
                session_id TEXT,
                created_at TIMESTAMP
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS leaderboard (
                user_name TEXT,
                role TEXT,
                total_score INTEGER,
                PRIMARY KEY (user_name, role)
            )
        """)
        conn.commit()
        conn.close()
        print("Database 'interview_db.sqlite' and tables automatically verified/created.")
    except Exception as e:
        print(f"Failed to auto-create database/tables: {e}")

init_db()

# =========================
# LOAD MODELS
# =========================
print("Loading Whisper Model...")
try:
    whisper_model = whisper.load_model("base")
    print("Whisper load complete!")
except Exception as e:
    print(f"Failed to load Whisper: {e}")
    whisper_model = None

# =========================
# PROMPTS
# =========================
def build_question_prompt(role, skills, difficulty):
    return f"""You are a {role} interviewer.
Skills: {', '.join(skills)}
You must ask ONE {difficulty} level question about these skills.
IMPORTANT RULES:
- ONLY output the exact question text.
- DO NOT provide the expected answer.
- DO NOT use prefixes like '**Question:**'.
- No pleasantries, no Markdown formatting."""

def evaluate_prompt(q, a):
    return f"""Evaluate answer strictly.
Question: {q}
Answer: {a}
Format:
Score: X/10
Feedback: explanation"""

# =========================
# SAFE AGENT (LLM CALL)
# =========================
def run_agent(prompt):
    try:
        model = BedrockModel(
            model_id="us.amazon.nova-pro-v1:0",
            region_name="us-east-1"
        )
        temp_agent = Agent(model=model)
        res = temp_agent(prompt)
        try:
            return res.message["content"][0]["text"]
        except:
            return str(res)
    except Exception as e:
        return f"Error connecting to AI: {str(e)}"

# =========================
# AUDIO GENERATION
# =========================
def speak(text):
    os.makedirs("audio", exist_ok=True)
    file_id = str(uuid.uuid4())
    file_path = f"audio/{file_id}.mp3"

    try:
        gTTS(text).save(file_path)
    except Exception as e:
        print(f"Failed to generate TTS: {e}")
    return file_path

# =========================
# DATA MODELS
# =========================
class StartInterviewRequest(BaseModel):
    name: str
    role: str
    skills: List[str]
    difficulty: str

class EvaluateAnswerRequest(BaseModel):
    name: str
    role: str
    skills: List[str]
    question: str
    answer: str
    audio_path: str
    session_id: str

# =========================
# ENDPOINTS
# =========================
@app.get("/")
def serve_frontend():
    return FileResponse("index.html")

@app.post("/api/upload_resume")
async def upload_resume(file: UploadFile = File(...)):
    try:
        content = await file.read()
        text = ""
        if file.filename.lower().endswith(".pdf"):
            reader = PyPDF2.PdfReader(io.BytesIO(content))
            for page in reader.pages:
                text += page.extract_text() + " "
        else:
            text = content.decode("utf-8", errors="ignore")
            
        prompt = f"Extract a comma-separated list of the top technical skills from this resume. Output ONLY the list of skills, nothing else.\nResume text: {text[:2000]}"
        skills_str = run_agent(prompt)
        
        # mock fallback if agent logic returns generic test string
        if "Can you elaborate" in skills_str or "Good answer!" in skills_str:
            skills = ["React", "Node.js", "Python", "SQL", "AWS"]
        else:
            skills = [s.strip() for s in skills_str.split(",") if s.strip()]
            
        return {"skills": skills[:15]}
    except Exception as e:
        print(f"Error parsing resume: {e}")
        return {"skills": ["JavaScript", "Python", "React", "Node.js", "SQL"]}

@app.post("/api/start")
def start_interview(req: StartInterviewRequest):
    prompt = build_question_prompt(req.role, req.skills, req.difficulty)
    question = run_agent(prompt)
    
    # Generate audio
    audio_path = speak(question)

    return {
        "question": question,
        "audio_path": audio_path,
        "session_id": str(uuid.uuid4())
    }

@app.post("/api/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    os.makedirs("uploads", exist_ok=True)
    temp_path = f"uploads/{uuid.uuid4()}_{file.filename}"
    
    async with aiofiles.open(temp_path, "wb") as f_out:
        content = await file.read()
        await f_out.write(content)
        
    if whisper_model is None:
        print("Whisper not loaded. Returning mock transcription.")
        return {"text": "I recently faced a situation where the database queries were very slow. I added indexing on frequently searched columns, and implemented an in-memory Redis cache for read-heavy endpoints. This reduced the average load time by 75%."}
        
    try:
        result = whisper_model.transcribe(temp_path)
        return {"text": result["text"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to transcribe: {str(e)}")

@app.post("/api/evaluate")
def evaluate_interview(req: EvaluateAnswerRequest):
    prompt = evaluate_prompt(req.question, req.answer)
    feedback = run_agent(prompt)

    match = re.search(r'(\d+)/10', feedback)
    score = int(match.group(1)) if match else 5

    try:
        conn = get_db_connection()
        if conn:
            cursor = conn.cursor()
            
            # Save interview
            cursor.execute("""
            INSERT INTO interviews
            (id, user_name, role, skills, question, answer, feedback, score, audio_path, session_id, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """, (
                str(uuid.uuid4()), req.name, req.role, ",".join(req.skills),
                req.question, req.answer, feedback, score, req.audio_path, req.session_id,
                datetime.datetime.now().isoformat()
            ))

            # Update Leaderboard
            cursor.execute("""
            INSERT INTO leaderboard (user_name, role, total_score)
            VALUES (?,?,?)
            ON CONFLICT (user_name, role)
            DO UPDATE SET total_score = leaderboard.total_score + ?
            """, (req.name, req.role, score, score))

            conn.commit()
            cursor.close()
            conn.close()
    except Exception as e:
        print(f"Error saving to DB: {e}")

    return {
        "feedback": feedback,
        "score": score
    }

@app.get("/api/leaderboard")
def get_leaderboard():
    try:
        conn = get_db_connection()
        if conn:
            cursor = conn.cursor()
            cursor.execute("SELECT user_name, role, total_score FROM leaderboard ORDER BY total_score DESC")
            users = cursor.fetchall()
            cursor.close()
            conn.close()
            return [{"user_name": u[0], "role": u[1], "score": u[2]} for u in users]
        return []
    except Exception as e:
        print(f"Error fetching leaderboard: {e}")
        return []

@app.get("/api/history/{user_name}")
def get_user_history(user_name: str):
    try:
        conn = get_db_connection()
        if conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT question, answer, feedback, score, created_at 
            FROM interviews 
            WHERE user_name=? 
            ORDER BY created_at DESC
            """, (user_name,))
            records = cursor.fetchall()
            cursor.close()
            conn.close()
            return [
                {
                    "question": r[0],
                    "answer": r[1],
                    "feedback": r[2],
                    "score": r[3],
                    "date": r[4]
                } for r in records
            ]
        return []
    except Exception as e:
        print(f"Error fetching history: {e}")
        return []

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
