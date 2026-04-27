import json
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# Initialize Groq LLM
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant"
)

# -------------------------------------------------------
# 🔹 1. DOUBT SOLVING FUNCTION (USED IN /ask-doubt)
# -------------------------------------------------------

def generate_answer(question: str, context: str) -> str:
    try:
        prompt = PromptTemplate.from_template(
            """You are a helpful AI tutor.

Use ONLY the following course content to answer the student's question.

Course Content:
{context}

Student Question:
{question}

Rules:
- Answer clearly and simply
- Do not add extra information
- If answer is not in content, say "I don't know"

Answer:"""
        )

        chain = prompt | llm

        response = chain.invoke({
            "context": context,
            "question": question
        })

        return response.content

    except Exception as e:
        print(f"Doubt LLM Error: {e}")
        return f"Error: {str(e)}"


# -------------------------------------------------------
# 🔹 2. CHAT FUNCTION (USED IN /chat)
# -------------------------------------------------------

def generate_chat_response(student_id: str, message: str, history: list) -> str:
    try:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a friendly, encouraging AI tutor.\n"
                    "Help students understand concepts clearly.\n"
                    "Keep answers simple, short, and conversational."
                )
            }
        ]

        # ✅ IMPORTANT: history already includes latest message
        messages.extend(history)

        # ❌ DO NOT append message again (avoids duplication bug)

        response = llm.invoke(messages)

        return response.content

    except Exception as e:
        print(f"Chat LLM Error: {e}")
        return "I'm having trouble right now. Please try again!"
    

def generate_quiz(context: str) -> list:
    try:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert teacher. Based ONLY on the provided context, generate 5 multiple-choice questions. "
                    "You MUST return the output strictly as a JSON list of objects. "
                    "Do not include markdown formatting like ```json. "
                    "Use this exact format: "
                    "[{\"question\": \"...\", \"options\": [\"A\", \"B\", \"C\", \"D\"], \"answer\": \"The correct option text\"}]"
                )
            },
            {
                "role": "user",
                "content": f"Context:\n{context}"
            }
        ]

        response = llm.invoke(messages)

        # 🔥 CLEAN RESPONSE (handles markdown issues)
        clean_text = response.content.replace("```json", "").replace("```", "").strip()

        # Convert to Python object
        quiz_data = json.loads(clean_text)

        return quiz_data

    except json.JSONDecodeError:
        print("❌ JSON Decode Error: AI returned invalid format")
        return []
    except Exception as e:
        print(f"❌ Quiz Generation Error: {e}")
        return []