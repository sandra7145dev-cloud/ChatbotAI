import os
import re
import math
import uuid
from collections import Counter
from pathlib import Path

from groq import Groq
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from pypdf import PdfReader
from docx import Document


# ============================================================
# 1. CONFIGURATION
# ============================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# Do not fail during import if GROQ_API_KEY is unset; surface a clear
# error when /chat is called so the web service can still start.
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


# ============================================================
# 2. LIGHTWEIGHT IN-MEMORY KNOWLEDGE STORE (NO TORCH / CHROMA)
# ============================================================

# Stores dicts: {"id": str, "source": str, "text": str, "tokens": Counter}
knowledge_chunks = []
doc_freq = Counter()

TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> Counter:
    return Counter(TOKEN_PATTERN.findall(text.lower()))


def rebuild_doc_freq() -> None:
    global doc_freq
    df = Counter()
    for item in knowledge_chunks:
        for term in item["tokens"]:
            df[term] += 1
    doc_freq = df


# ============================================================
# 3. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="SMS Fraud Intelligence Assistant",
    description="Lightweight RAG-based chatbot for understanding SMS fraud",
    version="1.0"
)

chat_histories = {}


# ============================================================
# 4. TEXT EXTRACTION
# ============================================================

def extract_text(file_path: str, extension: str) -> str:
    ext = extension.lower()

    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
            return file.read()

    if ext == ".pdf":
        reader = PdfReader(file_path)
        pages_text = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages_text)

    if ext == ".docx":
        document = Document(file_path)
        return "\n".join(paragraph.text for paragraph in document.paragraphs)

    raise ValueError("Unsupported file type.")


# ============================================================
# 5. TEXT CHUNKING
# ============================================================

def chunk_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []

    safe_overlap = max(0, min(overlap, chunk_size - 1))
    step = chunk_size - safe_overlap

    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks


# ============================================================
# 6. ADD DOCUMENTS TO IN-MEMORY STORE
# ============================================================

def add_document_to_database(text: str, filename: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0

    for chunk in chunks:
        knowledge_chunks.append({
            "id": str(uuid.uuid4()),
            "source": filename,
            "text": chunk,
            "tokens": tokenize(chunk)
        })

    rebuild_doc_freq()
    return len(chunks)


# ============================================================
# 7. RETRIEVE RELEVANT KNOWLEDGE (TF-IDF COSINE SIMILARITY)
# ============================================================

def retrieve_context(question: str, top_k: int = 3) -> str:
    total_chunks = len(knowledge_chunks)
    if total_chunks == 0:
        return ""

    query_tokens = tokenize(question)
    if not query_tokens:
        return "\n\n".join(item["text"] for item in knowledge_chunks[:top_k])

    # Compute IDF weights across chunks
    idf = {
        term: math.log((1 + total_chunks) / (1 + df)) + 1.0
        for term, df in doc_freq.items()
    }

    query_weights = {
        term: count * idf.get(term, 1.0)
        for term, count in query_tokens.items()
    }
    query_norm = math.sqrt(sum(w * w for w in query_weights.values()))
    if query_norm == 0:
        return ""

    scored = []
    for item in knowledge_chunks:
        chunk_tokens = item["tokens"]
        dot_product = 0.0
        chunk_norm_sq = 0.0

        for term, count in chunk_tokens.items():
            weight = count * idf.get(term, 1.0)
            chunk_norm_sq += weight * weight
            if term in query_weights:
                dot_product += weight * query_weights[term]

        chunk_norm = math.sqrt(chunk_norm_sq)
        score = (dot_product / (query_norm * chunk_norm)) if chunk_norm > 0 else 0.0
        scored.append((score, item["text"]))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_chunks = [text for score, text in scored[:top_k] if score > 0]

    # Fallback to first few chunks if no exact token overlap matched
    if not top_chunks:
        top_chunks = [item["text"] for item in knowledge_chunks[: min(top_k, total_chunks)]]

    return "\n\n".join(top_chunks)


# ============================================================
# 8. GROQ RESPONSE GENERATION
# ============================================================

def generate_answer(question: str, session_id: str) -> str:
    if not GROQ_API_KEY or client is None:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it in Render Environment Variables."
        )

    history = chat_histories.setdefault(session_id, [])
    context = retrieve_context(question)

    if not context.strip():
        context = "No knowledge document has been uploaded yet."

    system_prompt = f"""
You are SMS Fraud Intelligence Assistant.

You are a document-reading chatbot powered by RAG.

IMPORTANT RULES:

1. You can read and explain uploaded PDF, TXT, and DOCX files.
2. When the user asks "tell me about the file",
   "summarize the document", or similar questions,
   summarize the retrieved document content.
3. Answer questions using the retrieved document context.
4. Do not claim that a file is missing if its content is provided below.
5. Explain the content in simple, clear English.
6. If the user asks about SMS fraud, explain using the knowledge base.
7. If the answer is unavailable in the document,
   clearly state that the information was not found.
8. Never request OTPs, passwords, PINs, or bank details.

DOCUMENT CONTENT RETRIEVED FROM THE KNOWLEDGE BASE:

{context}

Use this document content to answer the user's question.
"""

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history[-6:])
    messages.append({"role": "user", "content": question})

    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.2,
        max_completion_tokens=1000
    )

    answer = completion.choices[0].message.content or ""

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})

    return answer


# ============================================================
# 9. CHAT REQUEST MODEL
# ============================================================

class ChatRequest(BaseModel):
    session_id: str
    message: str


# ============================================================
# 10. HOME PAGE
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def home():
    return HTMLResponse(HTML_PAGE)


# ============================================================
# 11. HEALTH CHECK
# ============================================================

@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "SMS Fraud Intelligence Assistant is running.",
        "total_chunks": len(knowledge_chunks)
    }


# ============================================================
# 12. DOCUMENT UPLOAD API
# ============================================================

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    allowed_extensions = [".pdf", ".txt", ".docx"]

    filename = Path(file.filename or "uploaded_file").name
    extension = Path(filename).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, TXT, and DOCX files are supported."
        )

    temporary_path = Path("/tmp") / f"{uuid.uuid4()}_{filename}"

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty."
            )

        temporary_path.write_bytes(content)

        extracted_text = extract_text(str(temporary_path), extension)

        if not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text found in the uploaded file."
            )

        chunks_added = add_document_to_database(extracted_text, filename)

        return {
            "message": "Document uploaded successfully!",
            "filename": filename,
            "chunks_added": chunks_added,
            "database_total_chunks": len(knowledge_chunks)
        }

    except HTTPException:
        raise

    except Exception as error:
        print(f"Document upload error: {error}")
        raise HTTPException(status_code=500, detail=str(error))

    finally:
        if temporary_path.exists():
            temporary_path.unlink()
        await file.close()


# ============================================================
# 13. CHAT API
# ============================================================

@app.post("/chat")
async def chat(request: ChatRequest):
    session_id = request.session_id.strip()
    message = request.message.strip()

    if not session_id:
        raise HTTPException(status_code=400, detail="Session ID cannot be empty.")

    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        answer = generate_answer(message, session_id)
        return {
            "session_id": session_id,
            "question": message,
            "answer": answer
        }

    except Exception as error:
        print(f"Chat error: {error}")
        raise HTTPException(status_code=500, detail=str(error))


# ============================================================
# 14. RESET CHAT API
# ============================================================

@app.post("/reset")
async def reset_chat(session_id: str = Form(...)):
    chat_histories[session_id] = []
    return {
        "message": "Chat history reset successfully.",
        "session_id": session_id
    }


# ============================================================
# 15. CHAT HISTORY API
# ============================================================

@app.get("/history/{session_id}")
async def get_history(session_id: str):
    history = chat_histories.get(session_id, [])
    return {
        "session_id": session_id,
        "history": history
    }


# ============================================================
# 16. HTML, CSS AND JAVASCRIPT FRONTEND
# ============================================================

HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>SMS Fraud Intelligence Assistant</title>

<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family: Arial, sans-serif;
    background: #eef2ff;
    color: #1e293b;
}

header {
    background: linear-gradient(135deg, #312e81, #4f46e5);
    color: white;
    padding: 25px;
    text-align: center;
}

header h1 {
    margin: 0;
    font-size: 27px;
}

header p {
    margin-top: 10px;
    color: #e0e7ff;
}

.container {
    max-width: 950px;
    margin: 25px auto;
    padding: 15px;
}

.upload-box {
    background: white;
    padding: 18px;
    border-radius: 12px;
    margin-bottom: 18px;
    box-shadow: 0 3px 10px #00000010;
}

.upload-box h3 {
    margin-top: 0;
}

button {
    background: #4f46e5;
    color: white;
    border: none;
    padding: 11px 17px;
    border-radius: 8px;
    cursor: pointer;
}

button:hover {
    background: #3730a3;
}

#uploadStatus {
    margin-top: 10px;
    color: #047857;
}

.chat-box {
    background: white;
    border-radius: 12px;
    height: 470px;
    overflow-y: auto;
    padding: 20px;
    box-shadow: 0 3px 10px #00000010;
}

.message {
    padding: 12px 15px;
    border-radius: 10px;
    margin: 12px 0;
    max-width: 85%;
    white-space: pre-wrap;
    line-height: 1.5;
}

.user {
    background: #e0e7ff;
    margin-left: auto;
}

.bot {
    background: #f1f5f9;
    margin-right: auto;
}

.input-area {
    display: flex;
    gap: 10px;
    margin-top: 15px;
}

input[type="text"] {
    flex: 1;
    padding: 14px;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    font-size: 15px;
}

.reset {
    background: #dc2626;
}

.reset:hover {
    background: #b91c1c;
}

.footer {
    text-align: center;
    margin-top: 20px;
    font-size: 13px;
    color: #64748b;
}

</style>

</head>

<body>

<header>

<h1>SMS Fraud Intelligence Assistant</h1>

<p>RAG-Based Conversational AI for SMS Fraud Awareness</p>

</header>

<div class="container">

<div class="upload-box">

<h3>Upload Knowledge Document</h3>

<p>Upload PDF, TXT, or DOCX files to build the chatbot's knowledge base.</p>

<input type="file" id="fileInput" accept=".pdf,.txt,.docx">

<button onclick="uploadFile()">Upload Document</button>

<div id="uploadStatus"></div>

</div>

<div class="chat-box" id="chatBox">

<div class="message bot">
Hello! I am your SMS Fraud Intelligence Assistant.
Upload a knowledge document and ask me questions about SMS fraud.
</div>

</div>

<div class="input-area">

<input
type="text"
id="messageInput"
placeholder="Ask a question about SMS fraud..."
onkeydown="if(event.key==='Enter') sendMessage()"
>

<button onclick="sendMessage()">Send</button>

<button class="reset" onclick="resetChat()">Reset</button>

</div>

<div class="footer">
AI Engineering Project | RAG | Groq | FastAPI
</div>

</div>

<script>

const sessionId = crypto.randomUUID();

const chatBox = document.getElementById("chatBox");


function addMessage(text, role) {

    const div = document.createElement("div");

    div.className = "message " + role;

    div.textContent = text;

    chatBox.appendChild(div);

    chatBox.scrollTop = chatBox.scrollHeight;
}


async function uploadFile() {

    const fileInput = document.getElementById("fileInput");

    const status = document.getElementById("uploadStatus");

    if (!fileInput.files.length) {

        status.textContent = "Please select a file.";

        return;
    }

    const formData = new FormData();

    formData.append("file", fileInput.files[0]);

    status.textContent = "Uploading and processing document...";

    try {

        const response = await fetch("/upload", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Upload failed.");
        }

        status.textContent =
            data.message + " Chunks: " + data.chunks_added;

    } catch (error) {

        status.textContent = "Error: " + error.message;
    }
}


async function sendMessage() {

    const input = document.getElementById("messageInput");

    const message = input.value.trim();

    if (!message) return;

    addMessage(message, "user");

    input.value = "";

    addMessage("Thinking...", "bot");

    const thinkingMessage = chatBox.lastElementChild;

    try {

        const response = await fetch("/chat", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                session_id: sessionId,
                message: message
            })

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Chat request failed.");
        }

        thinkingMessage.textContent = data.answer;

    } catch (error) {

        thinkingMessage.textContent =
            "Error: " + error.message;
    }

    chatBox.scrollTop = chatBox.scrollHeight;
}


async function resetChat() {

    const formData = new FormData();

    formData.append("session_id", sessionId);

    try {

        const response = await fetch("/reset", {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            throw new Error("Reset request failed.");
        }

        chatBox.innerHTML = "";

        addMessage(
            "Chat reset successfully. Ask me a new question!",
            "bot"
        );

    } catch (error) {

        addMessage(
            "Unable to reset chat: " + error.message,
            "bot"
        );
    }
}

</script>

</body>
</html>
"""
