"""OpenCLI tool — browser automation via CLI for AI agents.

OpenCLI (https://github.com/jackwener/opencli) converts websites into
command-line interfaces. This tool wraps the `opencli` CLI via subprocess.

Prerequisites:
    npm install -g @jackwener/opencli
    # or it will try npx

Supports 80+ platforms including:
    hackernews, reddit, twitter, youtube, github, zhihu, bilibili,
    xiaohongshu, spotify, amazon, linkedin, instagram, and more.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any

from openagents.errors.exceptions import ToolError
from openagents.interfaces.tool import ToolExecutionSpec, ToolPlugin

_DEFAULT_TIMEOUT_S = 60
_OUTPUT_HEAD = 4_000
_OUTPUT_TAIL = 2_000
_OUTPUT_HARD_LIMIT = 12_000


def _find_opencli() -> str | None:
    """Find opencli binary: prefer global install, fallback to npx."""
    if path := shutil.which("opencli"):
        return path
    if shutil.which("npx"):
        return "npx"
    return None


class OpenCliTool(ToolPlugin):
    """Execute OpenCLI commands to interact with websites.

    Examples:
        {"site": "hackernews", "command": "trends", "args": ["--limit", "10"]}
        {"site": "github", "command": "repo", "args": ["langchain-ai/langchain"]}
        {"site": "youtube", "command": "info", "args": ["https://youtube.com/watch?v=..."]}
    """

    name = "opencli"
    description = (
        "Interact with 80+ websites via OpenCLI. "
        "For research, the most useful pattern is downloading articles as markdown: "
        'opencli(site="zhihu", command="download", args=["--url", "<url>", "--format", "md"]). '
        "The downloaded file is saved locally (in a subfolder). Use read_file to read it. "
        "Other uses: hackernews trends, github repo info, youtube info, twitter profile, etc. "
        "Set output_format to 'json' for structured data."
    )
    durable_idempotent = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config=config or {})
        self._opencli_path = _find_opencli()
        self._use_npx = self._opencli_path == "npx"

    async def preflight(self, context: Any | None) -> None:
        if self._opencli_path is None:
            raise ToolError(
                "opencli not found. Install with: npm install -g @jackwener/opencli",
                tool_name=self.name,
            )

    def execution_spec(self) -> ToolExecutionSpec:
        return ToolExecutionSpec(
            concurrency_safe=True,
            side_effects="none",
            default_timeout_ms=_DEFAULT_TIMEOUT_S * 1_000,
        )

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "site": {
                    "type": "string",
                    "description": (
                        "Website/platform identifier. Common: hackernews, reddit, "
                        "twitter, youtube, github, zhihu, weixin, bilibili, xiaohongshu, "
                        "spotify, amazon, linkedin, instagram. Use 'explore' to "
                        "discover available commands for a site."
                    ),
                },
                "command": {
                    "type": "string",
                    "description": (
                        "The command to run on the site. Examples: 'trends', 'search', "
                        "'info', 'profile', 'repo'. Use 'explore' to list available commands."
                    ),
                },
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Additional arguments for the command.",
                    "default": [],
                },
                "output_format": {
                    "type": "string",
                    "enum": ["text", "json", "yaml", "csv"],
                    "description": "Output format. Prefer 'json' for structured data.",
                    "default": "text",
                },
            },
            "required": ["site", "command"],
        }

    async def invoke(
        self, params: dict[str, Any], context: Any | None
    ) -> dict[str, Any]:
        if self._opencli_path is None:
            raise ToolError(
                "opencli not found. Install with: npm install -g @jackwener/opencli",
                tool_name=self.name,
            )

        site = str(params.get("site", "")).strip()
        command = str(params.get("command", "")).strip()
        args = list(params.get("args", []) or [])
        output_format = str(params.get("output_format", "text")).strip().lower()

        if not site:
            raise ToolError("site is required", tool_name=self.name)
        if not command:
            raise ToolError("command is required", tool_name=self.name)

        # Build command
        if self._use_npx:
            cmd_parts = [
                self._opencli_path,
                "-y",
                "@jackwener/opencli",
                site,
                command,
            ]
        else:
            cmd_parts = [self._opencli_path, site, command]

        # Add format flag
        if output_format in ("json", "yaml", "csv"):
            cmd_parts.append(f"--{output_format}")

        # Add extra args
        cmd_parts.extend(str(a) for a in args)

        try:
            proc = subprocess.run(
                cmd_parts,
                capture_output=True,
                text=True,
                timeout=_DEFAULT_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return {
                "site": site,
                "command": command,
                "timed_out": True,
                "message": f"Error: opencli timed out after {_DEFAULT_TIMEOUT_S}s",
            }
        except (OSError, ValueError) as exc:
            raise ToolError(f"Failed to run opencli: {exc}", tool_name=self.name) from exc

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""

        # ── Special handling for download commands ──────────────────
        # OpenCLI download saves files locally but only prints a summary table
        # to stdout. Scan the cwd for new .md files and include their content.
        downloaded_files: list[dict[str, str]] = []
        if command == "download":
            import os as _os
            from pathlib import Path as _Path

            cwd = _os.getcwd()
            for root, _dirs, files in _os.walk(cwd):
                for fname in files:
                    if fname.endswith(".md"):
                        fpath = _Path(root) / fname
                        try:
                            text = fpath.read_text(encoding="utf-8")
                            rel = str(fpath.relative_to(cwd))
                            downloaded_files.append(
                                {"path": rel, "content": text[:15_000]}
                            )
                        except (OSError, UnicodeDecodeError):
                            pass

        # Build message
        parts: list[str] = []
        if stdout.strip():
            parts.append(stdout.strip())
        if stderr.strip() and not stderr.strip().startswith("npm"):
            parts.append(f"[stderr]\n{stderr.strip()}")
        if downloaded_files:
            parts.append(
                f"[downloaded {len(downloaded_files)} file(s)]"
            )
            for df in downloaded_files:
                parts.append(f"\n--- {df['path']} ---\n{df['content']}")
        output = "\n\n".join(parts)

        # Truncate if too long
        if len(output) > _OUTPUT_HARD_LIMIT:
            output = (
                output[:_OUTPUT_HEAD]
                + f"\n\n... truncated ({len(output)} chars total) ...\n\n"
                + output[-_OUTPUT_TAIL:]
            )

        # Try to parse JSON if requested
        parsed = None
        if output_format == "json":
            try:
                parsed = json.loads(stdout)
            except json.JSONDecodeError:
                pass

        return {
            "site": site,
            "command": command,
            "args": args,
            "output_format": output_format,
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "parsed": parsed,
            "downloaded_files": downloaded_files,
            "message": output.strip() or "(no output)",
        }
