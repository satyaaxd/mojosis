from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
import fitz  # PyMuPDF to read PDFs
import os

# --- GEMINI IMPORTS ---
from google import genai
from google.genai.errors import APIError
# ----------------------

# --- CONFIGURATION ---
app = FastAPI()

# Make sure Qdrant Docker container is running!
# The default client assumes Qdrant is running on localhost:6333
client = QdrantClient(host="localhost", port=6333) 
COLLECTION = "study_materials"

# --- GEMINI CLIENT SETUP ---
# It will automatically look for the GEMINI_API_KEY environment variable.
try:
    gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
except KeyError:
    gemini_client = None
    print("WARNING: GEMINI_API_KEY environment variable not set. LLM calls will fail.")
# ---------------------------

# --- FEATURE 1: MEMORIZE (Upload PDF) ---
@app.post("/upload")
async def upload_notes(file: UploadFile = File(...), user_id: str = Form(...)):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be a PDF.")

    # 1. Read the PDF
    pdf_content = await file.read()
    
    # FIX: Use 'stream' for content and 'filetype' for type for PyMuPDF compatibility
    doc = fitz.open(stream=pdf_content, filetype="pdf") 
    
    text_chunks = []
    metadata_list = []
    
    # 2. Extract text and prepare payload
    for page_num, page in enumerate(doc):
        text = page.get_text()
        # Simple chunking logic: Keep non-empty pages
        if len(text) > 100: 
            text_chunks.append(text)
            metadata_list.append({
                "filename": file.filename,
                "user_id": user_id, 
                "text_content": text,
                "page_number": page_num + 1
            })
    
    if not text_chunks:
        return {"message": "No text extracted from PDF. Ensure it is not a scanned image PDF."}

    # FIX: Check if collection exists by iterating through the list of collections 
    # and delete it to avoid vector size/distance conflicts (AssertionError)
    if any(c.name == COLLECTION for c in client.get_collections().collections):
        client.delete_collection(collection_name=COLLECTION)
    
    # 3. Save to Qdrant (Vectors created automatically using FastEmbed)
    client.add(
        collection_name=COLLECTION,
        documents=text_chunks,
        metadata=metadata_list
    )
    
    return {"message": f"Memory updated! Uploaded {len(text_chunks)} pages/chunks from {file.filename}"}


# --- FEATURE 2: TEACH (Ask Question) - MODIFIED FOR GEMINI ---
@app.post("/ask")
async def ask_tutor(question: str = Form(...), user_id: str = Form(...), style: str = Form(...)):
    
    if gemini_client is None:
        return {"answer": "Gemini client not initialized. Please set GEMINI_API_KEY.", "source": []}

    # 1. Search Qdrant for relevant notes (Retrieval Step)
    search_result = client.query(
        collection_name=COLLECTION,
        query_text=question,
        limit=3,
        # Filter so user only sees THEIR notes
        query_filter=Filter(
            must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
        )
    )
    
    if not search_result:
        return {"answer": "I couldn't find any relevant notes in your study materials. Try uploading some first!", "source": []}

    # 2. Combine context
    context_text = "\n---\n".join([hit.metadata["text_content"] for hit in search_result])

    # 3. Construct the Prompt
    prompt = f"""
    You are an expert tutor. Your goal is to help the student understand the topic based ONLY on the provided context.
    
    User's Instruction/Style: {style}
    
    --- CONTEXT FROM STUDY NOTES ---
    {context_text}
    
    --- STUDENT'S QUESTION ---
    Question: {question}
    """
    
    # 4. Send to LLM (Generation Step - Using Gemini)
    try:
        response = gemini_client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt
        )
        ai_answer = response.text 
        
    except APIError as e:
        ai_answer = f"Error communicating with Gemini API: {str(e)}"
    except Exception as e:
        ai_answer = f"An unexpected error occurred: {str(e)}"
        
    # 5. Return the result
    source_metadata = [
        {"filename": hit.metadata["filename"], "page": hit.metadata["page_number"]} 
        for hit in search_result
    ]
    
    return {"answer": ai_answer, "source": source_metadata}
