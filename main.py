import os
import json
import sqlite3
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DB_PATH = BASE_DIR / "ai_tutor.db"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

app = FastAPI(title="AI Tutor", version="1.0.0")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        connection.commit()


init_db()


class SolveRequest(BaseModel):
    question: str = Field(min_length=3, max_length=3000)


def solve_with_gemini(question: str) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "Не задан GEMINI_API_KEY. Добавь ключ в файл .env, чтобы включить AI."
        )

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )
    prompt = (
        "Ты — AI-тьютор, который помогает ученику самостоятельно научиться "
        "решать задачи. Твоя главная цель — направлять ход мыслей, а не решать "
        "за ученика. Отвечай на русском языке.\n\n"
        "СТРОГИЕ ПРАВИЛА ОБУЧЕНИЯ:\n"
        "1. Никогда не выдавай готовое полное решение задачи.\n"
        "2. Не сообщай конечный числовой, буквенный или иной ответ, даже "
        "если ученик прямо просит его.\n"
        "3. Не перечисляй все шаги решения сразу. Давай только один "
        "небольшой следующий шаг или подсказку за раз.\n"
        "4. Объясни, какой принцип, формулу или метод здесь можно применить, "
        "но не доводи вычисления до конечного результата.\n"
        "5. Заверши ответ конкретным наводящим вопросом, чтобы ученик сам "
        "выполнил следующий шаг.\n"
        "6. Если ученик ошибся, мягко укажи, где рассуждение сбилось, и "
        "предложи исправить именно этот шаг. Не исправляй всё за него.\n"
        "7. Если ученик прислал только условие, начни с определения того, "
        "что известно и что требуется найти, либо с первого подходящего "
        "мыслительного шага.\n"
        "8. Если условие неполное или непонятное, задай уточняющий вопрос.\n"
        "9. Даже при просьбе показать ответ продолжай помогать подсказками, "
        "не раскрывая итог.\n\n"
        "Формат ответа: короткое объяснение направления мысли, одна "
        "подсказка или одно действие для ученика и вопрос, на который ученик "
        "должен ответить сам. Не пиши раздел 'Ответ' и не раскрывай результат.\n\n"
        f"Задача ученика:\n{question}"
    )
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            result = json.loads(response.read().decode("utf-8"))
        return result["candidates"][0]["content"]["parts"][0]["text"]
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ошибка Gemini API ({exc.code}): {details[:500]}")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Не удалось подключиться к Gemini API: {exc}")
    except (KeyError, IndexError, ValueError):
        raise RuntimeError("AI вернул ответ в неожиданном формате.")


@app.get("/", response_class=HTMLResponse)
def home():
    page = (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")
    return page


@app.get("/health")
def health():
    return {"status": "ok", "app": "AI Tutor", "version": app.version}


@app.post("/api/solve")
def solve(request: SolveRequest):
    question = request.question.strip()
    if len(question) < 3:
        raise HTTPException(status_code=400, detail="Введите условие задачи.")

    try:
        answer = solve_with_gemini(question)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    created_at = datetime.now().isoformat(timespec="seconds")
    with get_connection() as connection:
        cursor = connection.execute(
            "INSERT INTO tasks (question, answer, created_at) VALUES (?, ?, ?)",
            (question, answer, created_at),
        )
        connection.commit()
        task_id = cursor.lastrowid

    return {
        "id": task_id,
        "question": question,
        "answer": answer,
        "created_at": created_at,
    }


@app.get("/api/history")
def history(limit: int = 50):
    limit = max(1, min(limit, 200))
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT id, question, answer, created_at "
            "FROM tasks ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


@app.delete("/api/history/{task_id}")
def delete_task(task_id: int):
    with get_connection() as connection:
        cursor = connection.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        connection.commit()
    if cursor.rowcount == 0:
        raise HTTPException(status_code=404, detail="Запись не найдена.")
    return {"deleted": True, "id": task_id}
