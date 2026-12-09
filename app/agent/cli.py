from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Sequence

from app.agent.approvals import decide
from app.agent.core import GeneralAgent
from app.agent.errors import InboxError
from app.agent.setup_check import check_setup
from app.agent.store import PENDING, AgentStore
from app.config import get_settings
from app.utils.logging import configure_logging

_STEP_MARKS = {"ok": "done", "queued": "waiting for you", "error": "failed"}
_CHECK_MARKS = {"ok": "[ ok ]", "warn": "[warn]", "missing": "[MISS]", "off": "[ -- ]"}


def _print_event(event: Dict[str, Any]) -> None:
    if event.get("type") == "tool":
        mark = _STEP_MARKS.get(str(event.get("status")), str(event.get("status")))
        print(f"  - {event.get('summary') or event.get('name')} [{mark}]", flush=True)
    elif event.get("type") == "text":
        print(f"\n{event['text']}\n", flush=True)


def _print_inbox(items: List[Dict[str, Any]]) -> None:
    if not items:
        print("Nothing here.")
        return
    for item in items:
        label = "APPROVE?" if item["kind"] == "approval" else "FOR YOU"
        print(f"{item['id']}  [{item['status']}]  {label}  {item['title']}")
        print(f"    {item['detail']}")
        if item.get("tool_input"):
            print(f"    call: {item['tool']} {json.dumps(item['tool_input'], ensure_ascii=False)[:600]}")
        if item.get("result"):
            print(f"    result: {str(item['result'])[:600]}")
        if item.get("note"):
            print(f"    note: {item['note']}")


def _cmd_run(args: argparse.Namespace) -> int:
    agent = GeneralAgent()
    print(f"Working on: {args.goal}\n")
    task = agent.run(args.goal, source="cli", on_event=_print_event)
    print(f"\n=== {task['status'].upper()} ({task['id']}) ===")
    if task.get("result"):
        print(task["result"])
    if task.get("error"):
        print(f"\nProblem: {task['error']}")
    usage = task.get("usage") or {}
    print(
        f"\nTokens: {usage.get('input_tokens', 0)} in, {usage.get('output_tokens', 0)} out, "
        f"{usage.get('cache_read_input_tokens', 0)} read from cache."
    )
    pending = agent.store.list_inbox(status=PENDING)
    if pending:
        print(f"\n{len(pending)} item(s) waiting for you: python -m app.agent inbox")
    return 0 if task["status"] == "completed" else 1


def _cmd_inbox(args: argparse.Namespace) -> int:
    store = AgentStore()
    store.recover_interrupted()
    _print_inbox(store.list_inbox(status=None if args.all else PENDING))
    return 0


def _cmd_decide(args: argparse.Namespace) -> int:
    settings = get_settings()
    try:
        item = decide(args.id, args.command, args.note, settings=settings, store=AgentStore(settings))
    except InboxError as exc:
        print(f"Cannot do that: {exc}")
        return 1
    _print_inbox([item])
    return 1 if item["status"] == "failed" else 0


def _cmd_tasks(args: argparse.Namespace) -> int:
    store = AgentStore()
    store.recover_interrupted()
    for task in store.list_tasks(limit=args.limit):
        print(f"{task['id']}  [{task['status']}]  {task['created_at'][:16]}  {task['goal'][:90]}")
        if args.verbose:
            for step in task.get("steps") or []:
                print(f"    - {step.get('summary')} [{step.get('status')}]")
            if task.get("result"):
                print(f"    {task['result']}")
            if task.get("error"):
                print(f"    Problem: {task['error']}")
    return 0


def _cmd_ventures(args: argparse.Namespace) -> int:
    store = AgentStore()
    ventures = store.list_ventures()
    if not ventures:
        print("No ventures yet.")
    for venture in ventures:
        print(f"{venture['name']}  [{venture.get('status')}]  ({venture.get('kind')})")
        if venture.get("summary"):
            print(f"    {venture['summary']}")
        for step in venture.get("next_steps") or []:
            print(f"    next: {step}")
    for row in store.ledger_summary()["by_venture"]:
        print(
            f"{row['venture']}: revenue {row['revenue']:.2f}, expenses {row['expense']:.2f}, "
            f"net {row['net']:.2f} {row['currency']}"
        )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    if args.online:
        print("Setup check, including a free test call to Anthropic...\n")
    else:
        print("Setup check (settings and disk only; add --online to test the Anthropic credentials)\n")
    report = check_setup(get_settings(), online=args.online)
    for check in report["checks"]:
        print(f"  {_CHECK_MARKS.get(check['status'], check['status'])} {check['label']}")
        print(f"         {check['detail']}")
        if check["fix"] and check["status"] != "ok":
            prefix = "To set up" if check["status"] == "off" else "Fix"
            print(f"         {prefix}: {check['fix']}")
    if report["ready"]:
        print("\nReady: the agent can run tasks. Items marked -- are optional.")
        return 0
    print("\nNot ready: fix the items marked MISS, then run this again.")
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.agent", description="General income agent")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Give the agent a task")
    run.add_argument("goal", help="What you want done, in plain words")
    run.set_defaults(func=_cmd_run)

    inbox = commands.add_parser("inbox", help="Show what is waiting for you")
    inbox.add_argument("--all", action="store_true", help="Include items already decided")
    inbox.set_defaults(func=_cmd_inbox)

    for name, help_text in (
        ("approve", "Approve a parked action; it runs now"),
        ("reject", "Turn down an inbox item"),
        ("done", "Mark something you were asked to do as done"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("id", help="Inbox id, e.g. req_1a2b3c4d")
        command.add_argument("--note", default=None, help="A note the agent will see next time")
        command.set_defaults(func=_cmd_decide)

    tasks = commands.add_parser("tasks", help="Show recent tasks")
    tasks.add_argument("--limit", type=int, default=10)
    tasks.add_argument("-v", "--verbose", action="store_true", help="Show each step and the final report")
    tasks.set_defaults(func=_cmd_tasks)

    ventures = commands.add_parser("ventures", help="Show ventures and money in/out")
    ventures.set_defaults(func=_cmd_ventures)

    check = commands.add_parser("check", help="Check what is connected and what is missing")
    check.add_argument("--online", action="store_true", help="Also test the Anthropic credentials (free)")
    check.set_defaults(func=_cmd_check)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(get_settings().log_level)
    return int(args.func(args))
