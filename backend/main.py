from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.routers.lesson import router as lesson_router
from backend.routers.image import router as image_router
from backend.routers.viva import router as viva_router
from backend.routers.video_quiz import router as video_quiz_router
from backend.routers.gpt_router import router as gpt_router
from backend.routers.dsa import router as dsa_router
from backend.routers.pdf import router as pdf_router

# Create FastAPI application
app = FastAPI(
    title="AI Tutor - Unified Learning Platform",
    description="AI-powered learning platform for university students",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register lesson generator router
app.include_router(lesson_router)

# Register image explanation router
app.include_router(image_router)

# Register viva examination router
app.include_router(viva_router)

# Video quiz router
app.include_router(video_quiz_router)

# GPT text generation router
app.include_router(gpt_router)

# DSA RAG tutor router
app.include_router(dsa_router)

# PDF RAG tutor router
app.include_router(pdf_router)

# Root endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to AI Tutor Platform",
        "status": "Running"
    }


# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "Healthy",
        "service": "AI Tutor Backend"
    }
