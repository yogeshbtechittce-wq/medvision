import os

class Settings:
    PROJECT_NAME: str = "MedVision AI Backend"
    SECRET_KEY: str = os.getenv("SECRET_KEY", "medvision-super-secret-key-change-in-prod")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24  # 1 day

    # Database URLs
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./medvision.db")
    
    # Storage configuration
    MEDIA_DIR: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media")
    
    # Vector DB / Knowledge base path
    KB_DIR: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "knowledge_base")
    
    # AI Simulation settings
    SIMULATE_DELAY: float = 2.0  # seconds

settings = Settings()

# Ensure directories exist
os.makedirs(settings.MEDIA_DIR, exist_ok=True)
os.makedirs(settings.KB_DIR, exist_ok=True)
