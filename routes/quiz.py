from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from services.faiss_db import embeddings, DB_PATH
from services.llm import generate_quiz
from langchain_community.vectorstores import FAISS
import os

router = APIRouter()

# Request model
class QuizRequest(BaseModel):
    subject: str
    chapter: str


@router.post("/generate-quiz")
async def create_quiz(request: QuizRequest):
    try:
        # 🔹 1. Check if FAISS DB exists
        if not os.path.exists(DB_PATH):
            raise HTTPException(
                status_code=404,
                detail="Knowledge base is empty. Upload content first."
            )
        
        print(f"[QUIZ] {request.subject} - {request.chapter}")

        # 🔹 2. Load FAISS DB
        vector_db = FAISS.load_local(
            DB_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
        
        # 🔹 3. Fetch relevant content
        search_results = vector_db.similarity_search(
            request.chapter,
            k=10,
            filter={
                "subject": request.subject,
                "chapter": request.chapter
            }
        )
        
        # 🔹 4. Handle no content
        if not search_results:
            raise HTTPException(
                status_code=404,
                detail="No content found for this chapter."
            )
        
        # 🔹 5. Combine chunks
        context = "\n\n".join([doc.page_content for doc in search_results])
        
        # 🔹 6. Generate quiz using LLM
        quiz = generate_quiz(context)
        
        # 🔹 7. Validate output
        if not quiz or not isinstance(quiz, list):
            raise HTTPException(
                status_code=500,
                detail="AI failed to generate valid quiz. Try again."
            )
        
        return {
            "status": "success",
            "subject": request.subject,
            "chapter": request.chapter,
            "total_questions": len(quiz),
            "quiz": quiz
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))