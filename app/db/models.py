from datetime import datetime
from typing import Optional
from sqlmodel import SQLModel, Field, create_engine, Session, select
import json


class Task(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    task_id: str = Field(index=True)
    prompt: str
    status: str = "queued"          # queued | running | done | failed
    weapon_plan: Optional[str] = None  # JSON string
    score: Optional[float] = None
    passed: Optional[bool] = None
    rounds: Optional[int] = None
    tokens_used: Optional[int] = None
    workspace_path: Optional[str] = None
    files_written: Optional[str] = None  # JSON list
    error_message: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None

    def get_weapon_plan(self) -> dict:
        if self.weapon_plan:
            try:
                return json.loads(self.weapon_plan)
            except Exception:
                pass
        return {}

    def get_files(self) -> list:
        if self.files_written:
            try:
                return json.loads(self.files_written)
            except Exception:
                pass
        return []


class EventLog(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    task_id: str = Field(index=True)
    event_type: str
    event_data: Optional[str] = None  # JSON
    created_at: datetime = Field(default_factory=datetime.utcnow)


DATABASE_URL = "sqlite:///./knights_agent.db"
engine = create_engine(DATABASE_URL, echo=False, connect_args={"check_same_thread": False})


def create_db():
    SQLModel.metadata.create_all(engine)


def get_session():
    with Session(engine) as session:
        yield session
