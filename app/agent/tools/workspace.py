from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from pydantic import Field

from app.agent.errors import ToolError
from app.agent.tools.base import Tool, ToolContext, ToolInput

_MAX_WRITE_CHARS = 400_000
_MAX_LISTED = 500


def _inside(root: Path, path: Path) -> bool:
    return path == root or root in path.parents


def resolve_in_workspace(root: Path, relative_path: str) -> Path:
    """Map a workspace-relative path to a real one, refusing anything outside the workspace.

    Links are followed before the check, so a link inside the workspace that
    points elsewhere is refused too. Shared by the agent's file tools and the
    dashboard's file viewer.
    """
    root = root.resolve()
    candidate = (root / relative_path.strip().lstrip("/\\")).resolve()
    if not _inside(root, candidate):
        raise ToolError("Paths must stay inside the agent workspace.")
    return candidate


def list_workspace(root: Path, folder: Path | None = None) -> List[Dict[str, Any]]:
    """Every file under ``folder`` (default: the whole workspace), sorted by path."""
    root = root.resolve()
    files: List[Dict[str, Any]] = []
    for path in sorted((folder or root).rglob("*")):
        if not path.is_file() or not _inside(root, path.resolve()):
            continue
        stat = path.stat()
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    return files


def _resolve(ctx: ToolContext, relative_path: str) -> Path:
    return resolve_in_workspace(ctx.settings.agent_workspace_path, relative_path)


class WriteInput(ToolInput):
    path: str = Field(description="Path inside the workspace, e.g. 'store/launch-plan.md'.")
    content: str = Field(description="Full text of the file. Replaces any existing file.")


def _write(ctx: ToolContext, args: WriteInput) -> Dict[str, Any]:
    if len(args.content) > _MAX_WRITE_CHARS:
        raise ToolError(f"File too large ({len(args.content)} characters). Split it into smaller files.")
    target = _resolve(ctx, args.path)
    if target == ctx.settings.agent_workspace_path.resolve():
        raise ToolError("Give a file path, not the workspace folder itself.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(args.content, encoding="utf-8")
    return {"saved": str(target), "characters": len(args.content)}


class ReadInput(ToolInput):
    path: str
    offset: int = Field(default=0, ge=0, description="Character to start from, for reading a long file in parts.")
    max_chars: int = Field(default=12_000, ge=1, le=18_000)


def _read(ctx: ToolContext, args: ReadInput) -> Dict[str, Any]:
    target = _resolve(ctx, args.path)
    if not target.is_file():
        raise ToolError(f"No such file in the workspace: {args.path}")
    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f"{args.path} is not a text file.") from exc
    chunk = text[args.offset : args.offset + args.max_chars]
    end = args.offset + len(chunk)
    return {
        "path": args.path,
        "total_characters": len(text),
        "content": chunk,
        "next_offset": end if end < len(text) else None,
    }


class ListInput(ToolInput):
    folder: str = Field(default="", description="Folder inside the workspace. Empty lists everything.")


def _list(ctx: ToolContext, args: ListInput) -> Dict[str, Any]:
    root = ctx.settings.agent_workspace_path.resolve()
    folder = _resolve(ctx, args.folder) if args.folder else root
    if not folder.is_dir():
        raise ToolError(f"No such folder in the workspace: {args.folder}")
    files = list_workspace(root, folder)
    return {
        "workspace": str(root),
        "files": files[:_MAX_LISTED],
        "not_shown": max(0, len(files) - _MAX_LISTED),
    }


WORKSPACE_TOOLS: List[Tool] = [
    Tool(
        name="workspace_write",
        description=(
            "Save a text file to the agent workspace on the owner's machine: plans, research notes, "
            "product copy, listings, page drafts, scripts, spreadsheets as CSV. Anything the owner "
            "will need to read or reuse belongs here rather than only in your final message."
        ),
        input_model=WriteInput,
        handler=_write,
    ),
    Tool(
        name="workspace_read",
        description="Read a text file from the agent workspace, in parts if it is long.",
        input_model=ReadInput,
        handler=_read,
    ),
    Tool(
        name="workspace_list",
        description=(
            "List files in the agent workspace. Check it at the start of a task that continues "
            "earlier work, so you build on what exists instead of redoing it."
        ),
        input_model=ListInput,
        handler=_list,
    ),
]
