from dotenv import load_dotenv
load_dotenv()

#Step1: Setup Pydantic Model (Schema Validation)
from pydantic import BaseModel
from typing import List


class RequestState(BaseModel):
    model_name: str
    model_provider: str
    system_prompt: str
    messages: List[str]
    allow_search: bool


#Step2: Setup AI Agent from FrontEnd Request
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging
from ai_agent import get_response_from_ai_agent
import os

ALLOWED_MODEL_NAMES=[
    "mixtral-8x7b-32768",
    "llama-3.1-70b-versatile",
    "gpt-4o-mini",
    # Local (Ollama) light models
    "llama3.2:3b",
    "phi3:mini",
    "mistral:7b",
]

PROVIDER_TO_MODELS={
    "Groq": ["mixtral-8x7b-32768", "llama-3.1-70b-versatile"],
    "OpenAI": ["gpt-4o-mini"],
    "Ollama": ["llama3.2:3b", "phi3:mini", "mistral:7b"],
}

logging.basicConfig(level=logging.INFO)
app=FastAPI(title="LangGraph AI Agent")

# Allow Streamlit (typically on http://localhost:8501) to call the API during local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # widen for local dev; tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/chat")
def chat_endpoint(request: RequestState): 
    """
    API Endpoint to interact with the Chatbot using LangGraph and search tools.
    It dynamically selects the model specified in the request
    """
    if request.model_name not in ALLOWED_MODEL_NAMES:
        return JSONResponse({"error": "Invalid model name. Select one from the dropdown in UI."}, status_code=400)
    if request.model_provider not in PROVIDER_TO_MODELS:
        return JSONResponse({"error": "Invalid provider. Choose 'Groq', 'OpenAI', or 'Ollama'."}, status_code=400)
    if request.model_name not in PROVIDER_TO_MODELS[request.model_provider]:
        return JSONResponse({"error": f"Model '{request.model_name}' is not available for provider '{request.model_provider}'."}, status_code=400)

    # Basic API key checks for clearer error messages
    if request.model_provider == "OpenAI" and not os.environ.get("OPENAI_API_KEY"):
        return JSONResponse({"error": "OPENAI_API_KEY not set. Add it to your environment or .env file."}, status_code=400)
    if request.model_provider == "Groq" and not os.environ.get("GROQ_API_KEY"):
        return JSONResponse({"error": "GROQ_API_KEY not set. Add it to your environment or .env file."}, status_code=400)
    # Ollama runs locally; no API key required
    
    llm_id = request.model_name
    query = request.messages
    allow_search = request.allow_search
    system_prompt = request.system_prompt
    provider = request.model_provider

    # Create AI Agent and get response from it! 
    response=get_response_from_ai_agent(llm_id, query, allow_search, system_prompt, provider)
    # Ensure consistent JSON response for frontend
    if isinstance(response, str):
        return {"answer": response}
    if isinstance(response, dict) and "error" in response:
        return JSONResponse(response, status_code=500)
    return {"answer": str(response)}

#Step3: Run app & Explore Swagger UI Docs
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=9999)