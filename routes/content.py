from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from services.faiss_db import process_and_store_content

router = APIRouter()

class UploadRequest(BaseModel):
    text: str
    subject: str
    chapter: str

@router.post("/upload-content")
async def upload_content(request: UploadRequest):
    try:
        # Validation
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")

        print(f"Uploading content for {request.subject} - {request.chapter}")

        # Process content
        num_chunks = process_and_store_content(
            text=request.text,
            subject=request.subject,
            chapter=request.chapter
        )

        return {
            "status": "success",
            "chunks_stored": num_chunks,
            "subject": request.subject,
            "chapter": request.chapter
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))