"""
BleedingEdge-Coder: implementation subagent, third stage of the squad
pipeline (see cli.squad). Not new machinery of its own -- this is the
squad's name for the existing, heavily-hardened cli.agent.run() tool loop
(file edits, shell commands, grep, web/github search, image viewing),
unchanged.
"""
from __future__ import annotations

from pathlib import Path

from . import agent as coding_agent

CODENAME = "BleedingEdge-Coder"


async def implement(
    task: str, codebase_ctx: str, root: Path, language: str, conversation: list[dict],
    *, model: str, max_tokens: int, max_rounds: int, context_budget: int,
    confirm_edit=None, images: list[dict] | None = None,
    protected_files: frozenset[str] | None = None,
) -> str:
    return await coding_agent.run(
        task, codebase_ctx, root, language, conversation,
        model=model, max_tokens=max_tokens, max_rounds=max_rounds,
        context_budget=context_budget, confirm_edit=confirm_edit, images=images,
        protected_files=protected_files,
    )
