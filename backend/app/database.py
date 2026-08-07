import json
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, ForeignKey, TypeDecorator
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from app.config import settings

# Engine setup
# For SQLite, enable multi-threading checks compatibility
connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Helper TypeDecorator to store lists/dicts as text in SQLite or JSON in PostgreSQL
class JSONEncodedDict(TypeDecorator):
    impl = Text

    def process_bind_param(self, value, dialect):
        if value is not None:
            return json.dumps(value)
        return None

    def process_result_value(self, value, dialect):
        if value is not None:
            try:
                return json.loads(value)
            except Exception:
                return {}
        return {}

# User Model
class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    reports = relationship("Report", back_populates="user")

# Report Model
class Report(Base):
    __tablename__ = "reports"

    id = Column(String, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    
    # Image info
    image_type = Column(String, nullable=False)  # Chest X-ray, Brain MRI, Eye Fundus
    original_filename = Column(String, nullable=False)
    filepath = Column(String, nullable=False)
    
    # Processed artifact paths
    original_url = Column(String, nullable=False)
    heatmap_url = Column(String, nullable=False)
    mask_url = Column(String, nullable=False)
    pdf_url = Column(String, nullable=True)
    
    # Analysis outputs
    disease = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    severity = Column(String, nullable=False)  # Normal, Mild, Moderate, Severe
    
    # Detailed findings, scientific evidence, recommendation checklist
    findings = Column(JSONEncodedDict, nullable=False)
    evidence = Column(JSONEncodedDict, nullable=False)
    recommendations = Column(JSONEncodedDict, nullable=False)
    quality_status = Column(JSONEncodedDict, nullable=False)  # blur, orientation, etc.
    
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="reports")

def init_db():
    Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
