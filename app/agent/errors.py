from __future__ import annotations


class ToolError(Exception):
    """A failure the model can act on: the message is returned to it as the tool result."""


class AgentConfigError(RuntimeError):
    """The agent cannot start: a dependency or credential is missing."""


class InboxError(Exception):
    """An inbox decision that cannot be applied (unknown item, wrong state or wrong kind)."""
