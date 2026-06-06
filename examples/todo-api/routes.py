from __future__ import annotations

import sqlite3
from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from database import get_db
from repository import TodoRepository
from schemas import TodoCreate, TodoRead, TodoUpdate

router = APIRouter(prefix="/todos", tags=["todos"])


def get_repository(
    connection: Annotated[sqlite3.Connection, Depends(get_db)],
) -> TodoRepository:
    return TodoRepository(connection)


@router.get("", response_model=list[TodoRead])
def list_todos(repository: Annotated[TodoRepository, Depends(get_repository)]) -> list[TodoRead]:
    return repository.list_todos()


@router.post("", response_model=TodoRead, status_code=status.HTTP_201_CREATED)
def create_todo(
    payload: TodoCreate,
    repository: Annotated[TodoRepository, Depends(get_repository)],
) -> TodoRead:
    return repository.create_todo(payload)


@router.get("/{todo_id}", response_model=TodoRead)
def get_todo(todo_id: int, repository: Annotated[TodoRepository, Depends(get_repository)]) -> TodoRead:
    return repository.get_todo(todo_id)


@router.put("/{todo_id}", response_model=TodoRead)
def update_todo(
    todo_id: int,
    payload: TodoUpdate,
    repository: Annotated[TodoRepository, Depends(get_repository)],
) -> TodoRead:
    return repository.update_todo(todo_id, payload)


@router.delete("/{todo_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_todo(
    todo_id: int,
    repository: Annotated[TodoRepository, Depends(get_repository)],
) -> Response:
    repository.delete_todo(todo_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
