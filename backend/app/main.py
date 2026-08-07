from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app.config import settings
from app.database import init_db
from app.routers import auth, analysis, reports
import os

# Initialize database
init_db()

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Enterprise Medical Imaging Decision Support Engine API",
    version="1.0.0"
)

# Set up CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://medvision-a3982.web.app",
        "https://medvision-a3982.firebaseapp.com",
        "http://localhost:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure media directory exists
os.makedirs(settings.MEDIA_DIR, exist_ok=True)

# Mount static files to serve original, heatmap, and mask images
app.mount("/media", StaticFiles(directory=settings.MEDIA_DIR), name="media")

# Include routers
app.include_router(auth.router)
app.include_router(analysis.router)
app.include_router(reports.router)

from fastapi.responses import RedirectResponse

@app.get("/")
def read_root():
    return RedirectResponse(url="/docs")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
