from __future__ import annotations

from typing import Dict, List

from app.agent.tools.base import Tool
from app.agent.tools.owner import OWNER_TOOLS
from app.agent.tools.shopify import SHOPIFY_TOOLS
from app.agent.tools.trading import TRADING_TOOLS
from app.agent.tools.ventures import VENTURE_TOOLS
from app.agent.tools.workspace import WORKSPACE_TOOLS


def all_tools() -> List[Tool]:
    """Every tool, in a fixed order.

    The order is part of the cached prompt prefix: changing it between
    requests would make every request pay full price for the tool list.
    """
    return [*VENTURE_TOOLS, *OWNER_TOOLS, *WORKSPACE_TOOLS, *TRADING_TOOLS, *SHOPIFY_TOOLS]


def tools_by_name() -> Dict[str, Tool]:
    return {tool.name: tool for tool in all_tools()}
