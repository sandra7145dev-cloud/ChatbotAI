import os
import uuid
import threading
from pathlib import Path

from groq import Groq
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from docx import Document


# ============================================================
# 1. CONFIGURATION
# ============================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# Do not fail while importing the app if the key is missing.
# This allows Render to start the web service and report the
# configuration issue through the API when chat is requested.
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


# ============================================================
# 2. CHROMADB AND EMBEDDING MODEL
# ============================================================

# This uses in-memory ChromaDB, matching the original notebook.
# Uploaded documents are lost when the process restarts.
chroma_client = chromadb.Client()

collection = chroma_client.get_or_create_collection(
    name="sms_fraud_knowledge"
)

embedding_model = None
embedding_model_lock = threading.Lock()


def get_embedding_model():
    """Load the embedding model only when it is first needed."""
    global embedding_model

    if embedding_model is None:
        with embedding_model_lock:
            if embedding_model is None:
                print("Loading SentenceTransformer model...")
                embedding_model = SentenceTransformer(
                    "all-MiniLM-L6-v2"
                )
                print("Embedding model loaded successfully.")

    return embedding_model


# ============================================================
# 3. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="SMS Fraud Intelligence Assistant",
    description="RAG-based chatbot for understanding SMS fraud",
    version="1.0"
)

chat_histories = {}


# ============================================================
# 4. TEXT EXTRACTION
# ============================================================

def extract_text(file_path, extension):
    extension = extension.lower()

    if extension == ".txt":
        with open(
            file_path,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as file:
            return file.read()

    elif extension == ".pdf":
        reader = PdfReader(file_path)
        text = ""

        for page in reader.pages:
            text += page.extract_text() or ""

        return text

    elif extension == ".docx":
        document = Document(file_path)

        return "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

    else:
        raise ValueError("Unsupported file type.")


# ============================================================
# 5. TEXT CHUNKING
# ============================================================

def chunk_text(text, chunk_size=700, overlap=100):
    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0
    step = chunk_size - overlap

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += step

    return chunks


# ============================================================
# 6. ADD DOCUMENTS TO CHROMADB
# ============================================================

def add_document_to_database(text, filename):
    chunks = chunk_text(text)

    if not chunks:
        return 0

    model = get_embedding_model()

    embeddings = model.encode(
        chunks,
        normalize_embeddings=True
    ).tolist()

    ids = [str(uuid.uuid4()) for _ in chunks]

    metadatas = [
        {"source": filename}
        for _ in chunks
    ]

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas
    )

    return len(chunks)


# ============================================================
# 7. RETRIEVE RELEVANT KNOWLEDGE
# ============================================================

def retrieve_context(question, top_k=3):
    total_chunks = collection.count()

    if total_chunks == 0:
        return ""

    model = get_embedding_model()

    query_embedding = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_chunks)
    )

    documents = results.get("documents", [[]])[0]

    return "\n\n".join(documents)


# ============================================================
# 8. GROQ RESPONSE GENERATION
# ============================================================

def generate_answer(question, session_id):
    if not GROQ_API_KEY or client is None:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it in Render Environment Variables."
        )

    if session_id not in chat_histories:
        chat_histories[session_id] = []

    history = chat_histories[session_id]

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

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    messages.extend(history[-6:])

    messages.append({
        "role": "user",
        "content": question
    })

    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.2,
        max_completion_tokens=1000
    )

    answer = completion.choices[0].message.content or ""

    history.append({
        "role": "user",
        "content": question
    })

    history.append({
        "role": "assistant",
        "content": answer
    })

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
        "message": "SMS Fraud Intelligence Assistant is running."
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

        extracted_text = extract_text(
            str(temporary_path),
            extension
        )

        if not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text found in the uploaded file."
            )

        chunks_added = add_document_to_database(
            extracted_text,
            filename
        )

        return {
            "message": "Document uploaded successfully!",
            "filename": filename,
            "chunks_added": chunks_added,
            "database_total_chunks": collection.count()
        }

    except HTTPException:
        raise

    except Exception as error:
        print(f"Document upload error: {error}")

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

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
        raise HTTPException(
            status_code=400,
            detail="Session ID cannot be empty."
        )

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    try:
        answer = generate_answer(
            message,
            session_id
        )

        return {
            "session_id": session_id,
            "question": message,
            "answer": answer
        }

    except Exception as error:
        print(f"Chat error: {error}")

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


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
AI Engineering Project | RAG | Groq | ChromaDB | FastAPI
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


# ============================================================
# 17. SERVER STARTUP
# ============================================================

# Do not call uvicorn.run() here.
# Render starts the application using:
# uvicorn main:app --host 0.0.0.0 --port $PORT
