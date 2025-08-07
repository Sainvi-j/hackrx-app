import os
import hashlib
import time
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from typing import List
from PyPDF2 import PdfReader
import docx
from transformers import pipeline, AutoTokenizer, AutoModel
import torch
from pinecone import Pinecone, ServerlessSpec
import requests
from urllib.parse import urlparse
import logging
import psutil

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="LLM-Powered Query-Retrieval System")

@app.get("/")
@app.head("/")
async def health_check():
    logger.info("Health check accessed")
    return {"status": "ok"}

PINECONE_INDEX_NAME = "policy-index"
try:
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if PINECONE_INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
    index = pc.Index(PINECONE_INDEX_NAME)
    logger.info("Pinecone initialized successfully")
except Exception as e:
    logger.error(f"Pinecone initialization failed: {e}")
    raise

tokenizer = None
embed_model = None
qa_model = None

def init_models():
    global tokenizer, embed_model, qa_model
    if tokenizer is None:
        logger.info(f"Memory before model load: {psutil.Process().memory_info().rss / 1024 / 1024:.2f} MB")
        try:
            tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", model_max_length=32)
            embed_model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
            qa_model = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")
            logger.info(f"Memory after model load: {psutil.Process().memory_info().rss / 1024 / 1024:.2f} MB")
            logger.info("Models initialized")
        except Exception as e:
            logger.error(f"Model initialization failed: {e}")
            raise

class QueryRequest(BaseModel):
    documents: str
    questions: List[str]

class QueryResponse(BaseModel):
    answers: List[str]

def extract_text_from_pdf(url: str) -> str:
    start_time = time.time()
    try:
        if url.startswith("file://"):
            reader = PdfReader(url.replace("file://", ""))
        else:
            response = requests.get(url)
            response.raise_for_status()
            with open("temp.pdf", "wb") as f:
                f.write(response.content)
            reader = PdfReader("temp.pdf")
        text = "".join(page.extract_text() or "" for page in reader.pages)
        if not url.startswith("file://"):
            os.remove("temp.pdf")
        logger.info(f"PDF extraction took {time.time() - start_time:.2f}s")
        return text
    except Exception as e:
        logger.error(f"PDF error: {e}")
        raise HTTPException(status_code=500, detail="Failed to process PDF")

def extract_text_from_docx(url: str) -> str:
    start_time = time.time()
    try:
        response = requests.get(url)
        response.raise_for_status()
        with open("temp.docx", "wb") as f:
            f.write(response.content)
        doc = docx.Document("temp.docx")
        text = "\n".join(para.text for para in doc.paragraphs)
        os.remove("temp.docx")
        logger.info(f"DOCX extraction took {time.time() - start_time:.2f}s")
        return text
    except Exception as e:
        logger.error(f"DOCX error: {e}")
        raise HTTPException(status_code=500, detail="Failed to process DOCX")

def get_doc_id(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()

def process_and_embed_document(text: str, doc_id: str):
    start_time = time.time()
    existing = index.query(
        vector=[0] * 384,
        top_k=1,
        filter={"doc_id": doc_id},
        include_metadata=True
    )
    if existing["matches"]:
        logger.info(f"Document {doc_id} already embedded, skipping. Cache check took {time.time() - start_time:.2f}s")
        return
    chunk_size = 20
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size-6)]
    batch_size = 1
    init_models()
    try:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=32)
            with torch.no_grad():
                embeddings = embed_model(**inputs).last_hidden_state.mean(dim=1).numpy()
            vectors = [
                (f"{doc_id}_chunk_{i+j}", embedding.tolist(), {"text": chunk, "doc_id": doc_id})
                for j, (chunk, embedding) in enumerate(zip(batch, embeddings))
            ]
            index.upsert(vectors=vectors)
        logger.info(f"Embedded {len(chunks)} chunks for document {doc_id} in {time.time() - start_time:.2f}s")
    except Exception as e:
        logger.error(f"Embedding failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to embed document")

def semantic_search(query: str, top_k: int = 1) -> List[dict]:
    start_time = time.time()
    init_models()
    logger.info(f"Memory before semantic search: {psutil.Process().memory_info().rss / 1024 / 1024:.2f} MB")
    try:
        inputs = tokenizer(query, return_tensors="pt", padding=True, truncation=True, max_length=32)
        with torch.no_grad():
            query_embedding = embed_model(**inputs).last_hidden_state.mean(dim=1).numpy()[0]
        results = index.query(vector=query_embedding.tolist(), top_k=top_k, include_metadata=True)
        logger.info(f"Semantic search took {time.time() - start_time:.2f}s")
        logger.info(f"Memory after semantic search: {psutil.Process().memory_info().rss / 1024 / 1024:.2f} MB")
        return results["matches"]
    except Exception as e:
        logger.error(f"Semantic search failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to perform semantic search")

def process_query(query: str, relevant_chunks: List[dict]) -> str:
    start_time = time.time()
    context = "\n".join(chunk["metadata"]["text"] for chunk in relevant_chunks)
    if not context:
        return "No relevant information found in the document."
    try:
        result = qa_model(question=query, context=context)
        answer = result["answer"]
        score = result["score"]
        explanation = f"Answer: {answer} (Confidence: {score:.2f}). Based on document context: {context[:200]}..."
        logger.info(f"Query processing took {time.time() - start_time:.2f}s")
        return explanation
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        return f"Error processing query: {str(e)}"

logger.info(f"Starting uvicorn on port {os.environ.get('PORT', '8000')}")

@app.post("/hackrx/run", response_model=QueryResponse)
async def run_query(request: QueryRequest, authorization: str = Header(...)):
    start_time = time.time()
    logger.info(f"Memory before request: {psutil.Process().memory_info().rss / 1024 / 1024:.2f} MB")
    expected_token = f"Bearer {os.environ.get('HACKRX_BEARER_TOKEN')}"
    logger.info(f"Received Authorization: {authorization}, Expected: {expected_token}")
    if authorization != expected_token:
        raise HTTPException(status_code=401, detail="Invalid authorization token")
    doc_url = request.documents
    file_extension = os.path.splitext(urlparse(doc_url).path)[1].lower()
    doc_id = get_doc_id(doc_url)
    logger.info(f"Processing document ID: {doc_id}")
    existing = index.query(
        vector=[0] * 384,
        top_k=1,
        filter={"doc_id": doc_id},
        include_metadata=True
    )
    if not existing["matches"]:
        try:
            if file_extension == ".pdf":
                text = extract_text_from_pdf(doc_url)
            elif file_extension == ".docx":
                text = extract_text_from_docx(doc_url)
            else:
                raise HTTPException(status_code=400, detail="Unsupported file format")
            process_and_embed_document(text, doc_id)
        except Exception as e:
            logger.error(f"Document processing failed: {e}")
            raise HTTPException(status_code=500, detail="Failed to process document")
    answers = []
    for question in request.questions:
        relevant_chunks = semantic_search(question)
        answer = process_query(question, relevant_chunks)
        answers.append(answer)
    logger.info(f"Total request took {time.time() - start_time:.2f}s")
    logger.info(f"Memory after request: {psutil.Process().memory_info().rss / 1024 / 1024:.2f} MB")
    return QueryResponse(answers=answers)

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    logger.info(f"Running uvicorn on port {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)