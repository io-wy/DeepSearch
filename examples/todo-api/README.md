# Todo API Example

一个最小可运行的 FastAPI Todo 后端示例，使用 SQLite 做持久化。

## 功能

- `GET /health` 健康检查
- `GET /todos` 获取 Todo 列表
- `POST /todos` 创建 Todo
- `GET /todos/{todo_id}` 获取单个 Todo
- `PUT /todos/{todo_id}` 更新 Todo
- `DELETE /todos/{todo_id}` 删除 Todo

Todo 字段：

- `title`
- `description`
- `completed`
- `created_at`

`created_at` 会在创建时自动写入，存储为 UTC 时间。

## 启动

在 `examples/todo-api` 目录执行：

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

访问：

- Swagger UI: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`

SQLite 数据文件默认位于当前目录下的 `todo.db`。
