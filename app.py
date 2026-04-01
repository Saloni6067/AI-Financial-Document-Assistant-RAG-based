from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from pathlib import Path
import shutil
import os

from rag import process_pdf, ask_question

app = FastAPI()

vector_db = None
TEMPLATE_PATH = Path("templates/index.html")


class AskRequest(BaseModel):
    query: str


@app.get("/", response_class=HTMLResponse)
def home():
    if not TEMPLATE_PATH.exists():
        return HTMLResponse("<h1>index.html not found</h1>", status_code=404)

    return HTMLResponse(TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.post("/upload/")
async def upload_pdf(file: UploadFile = File(...)):
    global vector_db

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    file_path = f"temp_{file.filename}"

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        vector_db = process_pdf(file_path)
        return {"message": "PDF processed successfully"}
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


@app.post("/ask/")
async def ask(payload: AskRequest):
    global vector_db

    if vector_db is None:
        return {"answer": "Please upload a PDF first."}

    answer = ask_question(vector_db, payload.query)
    return {"answer": answer}