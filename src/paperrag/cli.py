"""Command line entry point: `paperrag <command>`."""

from __future__ import annotations

import argparse
import sys

from .config import get_settings
from .llm import Message, cost_usd, get_llm


def _llm_check(args: argparse.Namespace) -> int:
    """Send one prompt through the configured provider and print usage and cost."""
    settings = get_settings()
    llm = get_llm(settings)
    print(f"provider={llm.name} model={llm.model}", file=sys.stderr)
    final = None
    for event in llm.stream([Message(role="user", content=args.prompt)]):
        if event.type == "text":
            print(event.text, end="", flush=True)
        else:
            final = event.response
    print()
    if final is not None:
        cost = cost_usd(final.provider, final.model, final.usage)
        print(
            f"served_by={final.model} input_tokens={final.usage.input_tokens} "
            f"output_tokens={final.usage.output_tokens} cost_usd={cost}",
            file=sys.stderr,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="paperrag")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("llm-check", help="send one prompt through the configured LLM provider")
    check.add_argument("prompt")
    check.set_defaults(func=_llm_check)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
