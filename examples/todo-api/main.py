from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from database import init_db
from routes import router as todo_router


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Todo API", version="1.0.0", lifespan=lifespan)
app.include_router(todo_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
