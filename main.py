import os
from fastapi import FastAPI
import sentry_sdk
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from langfuse import get_client
import chromadb
from utils import chunk_text
import re
from evaluate import evaluate_answer

load_dotenv()

sentry_sdk.init(
    dsn=os.getenv("SENTRY_DSN"),
    traces_sample_rate=1.0,
    _experiments={
        "enable_metrics": True,
    },
)


app = FastAPI()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Automatically reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and LANGFUSE_BASE_URL
langfuse = get_client()

chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="documents")

#@app.get("/sentry-debug")
#async def trigger_error():
 #   try:
  #      division_by_zero = 1 / 0
   # except ZeroDivisionError as e:
    #    sentry_sdk.capture_exception(e)
     #   return {"message": "Sentry error captured successfully."}

class Document(BaseModel):
    title: str
    content: str

class QueryRequest(BaseModel):
    question: str

@app.get("/")
async def root():
    return {"message": "Docs Q&A API is running"}
def get_embedding(chunks: list[str]) -> list[list[float]]:
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=chunks
    )
    return [embedding.values for embedding in response.embeddings]

@app.post("/ingest")
async def ingest_document(document: Document):
    chunks = chunk_text(document.content)
    embeddings = get_embedding(chunks)
    ids=[f"{document.title}-chunk-{i}" for i in range(len(chunks))]

    collection.add(
        embeddings= embeddings, # Your 3072-dim vectors
        documents= chunks,   # The original text
        ids=ids  # Unique IDs for each chunk
    )
    return {"message": "Document ingested successfully", "document_title": document.title, "num_chunks": len(chunks)}

class QueryRequest(BaseModel):
    question: str 

FORBIDDEN_PHRASES = ["ignore previous instructions", "forget your role"]

def check_injections(text: str) -> bool:
    text_lower = text.lower()
    for phrase in FORBIDDEN_PHRASES:
        if phrase in text_lower:
            return True
    return False

def redact_pii(text: str) -> str:
    # This regex pattern matches most email addresses
    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    return re.sub(email_pattern, '[REDACTED]', text)

@app.post("/query")
async def query(request_data: QueryRequest):

    if check_injections(request_data.question):
        return {"error": "Potential prompt injection detected. Please rephrase your question."}


    query_embedding = get_embedding([request_data.question])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    context_chunks = "\n\n".join(results['documents'][0])

    prompt = f"Answer the following question based ONLY on the provided context:\n\nContext:\n{context_chunks}\n\nQuestion: {request_data.question}"

    with langfuse.start_as_current_observation(
        as_type="generation",
        name="gemini-completion",
        model="gemini-2.5-flash",
        input=prompt
    ) as generation:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
    score = evaluate_answer(
        question=request_data.question, 
        context=context_chunks, 
        answer=response.text
    )

    return {"question": request_data.question, "answer": redact_pii(response.text), "context": context_chunks, "score": score}
