from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from database import DATABASE_PATH
from main import app

client = TestClient(app)


def setup_function() -> None:
    db_path = Path(DATABASE_PATH)
    if db_path.exists():
        db_path.unlink()


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_todo_crud_flow() -> None:
    create_response = client.post(
        "/todos",
        json={
            "title": "Ship backend",
            "description": "Implement SQLite persistence",
            "completed": False,
        },
    )
    assert create_response.status_code == 201
    created_todo = create_response.json()
    assert created_todo["title"] == "Ship backend"
    assert created_todo["description"] == "Implement SQLite persistence"
    assert created_todo["completed"] is False
    assert created_todo["created_at"]

    todo_id = created_todo["id"]

    get_response = client.get(f"/todos/{todo_id}")
    assert get_response.status_code == 200
    assert get_response.json()["id"] == todo_id

    list_response = client.get("/todos")
    assert list_response.status_code == 200
    assert len(list_response.json()) == 1

    update_response = client.put(
        f"/todos/{todo_id}",
        json={
            "title": "Ship backend v2",
            "description": "CRUD is complete",
            "completed": True,
        },
    )
    assert update_response.status_code == 200
    updated_todo = update_response.json()
    assert updated_todo["title"] == "Ship backend v2"
    assert updated_todo["completed"] is True
    assert updated_todo["created_at"] == created_todo["created_at"]

    delete_response = client.delete(f"/todos/{todo_id}")
    assert delete_response.status_code == 204

    missing_response = client.get(f"/todos/{todo_id}")
    assert missing_response.status_code == 404
    assert missing_response.json() == {"detail": "Todo not found"}
