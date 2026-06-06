from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from fastapi import HTTPException

from schemas import TodoCreate, TodoRead, TodoUpdate


class TodoRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def list_todos(self) -> list[TodoRead]:
        rows = self.connection.execute(
            "SELECT id, title, description, completed, created_at FROM todos ORDER BY id DESC"
        ).fetchall()
        return [self._row_to_todo(row) for row in rows]

    def get_todo(self, todo_id: int) -> TodoRead:
        row = self.connection.execute(
            "SELECT id, title, description, completed, created_at FROM todos WHERE id = ?",
            (todo_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Todo not found")
        return self._row_to_todo(row)

    def create_todo(self, payload: TodoCreate) -> TodoRead:
        created_at = datetime.now(timezone.utc).isoformat()
        cursor = self.connection.execute(
            """
            INSERT INTO todos (title, description, completed, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (payload.title, payload.description, int(payload.completed), created_at),
        )
        self.connection.commit()
        return self.get_todo(cursor.lastrowid)

    def update_todo(self, todo_id: int, payload: TodoUpdate) -> TodoRead:
        existing = self.connection.execute(
            "SELECT id FROM todos WHERE id = ?",
            (todo_id,),
        ).fetchone()
        if existing is None:
            raise HTTPException(status_code=404, detail="Todo not found")

        self.connection.execute(
            """
            UPDATE todos
            SET title = ?, description = ?, completed = ?
            WHERE id = ?
            """,
            (payload.title, payload.description, int(payload.completed), todo_id),
        )
        self.connection.commit()
        return self.get_todo(todo_id)

    def delete_todo(self, todo_id: int) -> None:
        cursor = self.connection.execute("DELETE FROM todos WHERE id = ?", (todo_id,))
        self.connection.commit()
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Todo not found")

    @staticmethod
    def _row_to_todo(row: sqlite3.Row) -> TodoRead:
        return TodoRead(
            id=row["id"],
            title=row["title"],
            description=row["description"],
            completed=bool(row["completed"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )
