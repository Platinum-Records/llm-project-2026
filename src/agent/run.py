"""Run the agent from the command line.

    python -m src.agent.run "Scrie o poezie populară despre fântâna satului."
    python -m src.agent.run "Scrie o strofă de rap despre Cluj." --model gemini --gemini-model gemini-3.5-flash-lite

The default model is the project's SLM (Qwen3-4B, needs a GPU: see
notebooks/week9_agent_demo.ipynb). Retrieval needs Qdrant with the corpus ingested
(python -m src.rag.baseline ingest); without it the agent writes without context.
"""
import argparse
import asyncio
import json
import os
import sys
import textwrap
from pathlib import Path

from mcp import Client, StdioServerParameters

from src.agent.agent import MAX_REVISIONS, run_agent
from src.finetune.compare_models import API_MODELS, MODELS, make_generator

ROOT = Path(__file__).resolve().parents[2]
LABELS = {"route": "Mode router", "tools": "MCP tools", "retrieve": "retrieve_context", "draft": "Draft",
          "revision": "Revision", "final": "Result", "clarify": "Mode router"}


def show(kind, data):
    """Print each step as it happens, for the demo."""
    title = LABELS[kind] + (f" {data['round']}" if kind == "revision" else "")
    if kind == "route":
        print(f"[{title}] {data['mode']} ({data['how']})")
    elif kind == "tools":
        print(f"[{title}] {', '.join(data['available'])}")
    elif kind == "retrieve":
        print(f"[{title}] " + (", ".join(data["ids"]) if data["ids"] else f"no context ({data.get('error', 'no hits')[:120]})"))
    elif kind in ("draft", "revision"):
        print(f"[{title}]\n" + textwrap.indent(data["text"], "    "))
        print(f"    syllables {data['syllables']}, rhyme {data['rhyme_scheme']}")
        print("    " + ("✓ all checks passed" if not data["problems"] else "✗ " + "\n    ✗ ".join(data["problems"])))
    elif kind == "final":
        print(f"[{title}] {data['status']} (draft from round {data['chosen_round']})\n")
    elif kind == "clarify":
        print(f"[{title}] {data['question']}")


async def main_async(args):
    llm = make_generator(args.model, dry_run=args.dry_run, gemini_model=args.gemini_model,
                         min_interval=args.min_interval)
    params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], cwd=ROOT,
                                   env={**os.environ, "RAG_METHOD": args.retrieval})
    results = []
    async with Client(params) as client:
        for prompt in args.prompts:
            print(f"=== {prompt}")
            result = await run_agent(prompt, llm, client, mode=args.mode, max_revisions=args.max_revisions,
                                     on_step=show)
            if result["status"] == "needs_mode" and sys.stdin.isatty():
                answer = input("> ").strip().lower()
                if answer in ("folk", "rap"):
                    result = await run_agent(prompt, llm, client, mode=answer,
                                             max_revisions=args.max_revisions, on_step=show)
            results.append({"prompt": prompt, "model": args.model, **result})
    llm.close()
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Trace saved to {args.json}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompts", nargs="+", help="One or more requests, in Romanian.")
    parser.add_argument("--mode", choices=["folk", "rap"], help="Skip the mode router.")
    parser.add_argument("--model", choices=sorted(MODELS) + sorted(API_MODELS), default="qwen3-4b",
                        help="qwen3-4b (default, the project's SLM), gemma3-4b, or gemini (commercial baseline).")
    parser.add_argument("--gemini-model", default=API_MODELS["gemini"])
    parser.add_argument("--min-interval", type=float, default=5.0, help="Seconds between Gemini calls.")
    parser.add_argument("--retrieval", choices=["hybrid", "dense"], default="hybrid",
                        help="hybrid = E3 best setup (default); dense = Week 8 baseline.")
    parser.add_argument("--max-revisions", type=int, default=MAX_REVISIONS)
    parser.add_argument("--dry-run", action="store_true", help="Fixed stand-in model: tests the loop without a GPU or key.")
    parser.add_argument("--json", type=Path, help="Save the full trace to this file.")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
