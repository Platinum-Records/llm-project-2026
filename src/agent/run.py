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
from src.finetune.compare_models import ADAPTERS, API_MODELS, MODELS, make_generator

ROOT = Path(__file__).resolve().parents[2]
LABELS = {"route": "Mode router", "tools": "MCP tools", "retrieve": "retrieve_context", "draft": "Draft",
          "revision": "Revision", "final": "Result", "clarify": "Mode router", "stop": "Stop"}


def server_command(log_path):
    """Start the MCP server with its log output (stderr) in a file.

    Rich log lines from the server would otherwise mix with the agent's output and can
    freeze notebook output views; the file keeps them for troubleshooting.
    """
    code = ("import os, runpy; "
            f"fd = os.open({str(log_path)!r}, os.O_WRONLY | os.O_CREAT | os.O_APPEND); os.dup2(fd, 2); "
            "runpy.run_module('mcp_server.server', run_name='__main__')")
    return [sys.executable, "-c", code]


def show(kind, data):
    """Print each step as it happens, for the demo."""
    title = LABELS[kind] + (f" {data['round']}" if kind == "revision" else "")
    if kind in ("draft", "revision") and data.get("sampled"):
        title += ", varied"
    if kind == "route":
        print(f"[{title}] {data['mode']} ({data['how']})")
    elif kind == "tools":
        print(f"[{title}] {', '.join(data['available'])}")
    elif kind == "retrieve":
        print(f"[{title}] " + (", ".join(data["ids"]) if data["ids"] else
                               f"no context ({data.get('error', 'no hits')[:120]}; see the MCP server log)"))
    elif kind in ("draft", "revision"):
        print(f"[{title}]\n" + textwrap.indent(data["text"], "    "))
        print(f"    syllables {data['syllables']}, rhyme {data['rhyme_scheme']}")
        print("    " + ("✓ all checks passed" if not data["problems"] else "✗ " + "\n    ✗ ".join(data["problems"])))
        if data.get("repeated"):
            print("    (same verse as an earlier draft)")
    elif kind == "final":
        print(f"[{title}] {data['status']} (draft from round {data['chosen_round']})\n")
    elif kind == "stop":
        print(f"[{title}] no progress: the varied revision repeated an earlier draft")
    elif kind == "clarify":
        print(f"[{title}] {data['question']}")


async def main_async(args):
    args.server_log.parent.mkdir(parents=True, exist_ok=True)
    llm = make_generator(args.model, dry_run=args.dry_run, gemini_model=args.gemini_model,
                         min_interval=args.min_interval, adapter=args.adapter,
                         repetition_penalty=args.repetition_penalty)
    command = server_command(args.server_log.resolve())
    params = StdioServerParameters(command=command[0], args=command[1:], cwd=ROOT,
                                   env={**os.environ, "RAG_METHOD": args.retrieval})
    print(f"MCP server log: {args.server_log.resolve()}")
    results = []
    async with Client(params) as client:
        for prompt in args.prompts:
            print(f"=== {prompt}")
            result = await run_agent(prompt, llm, client, mode=args.mode, max_revisions=args.max_revisions,
                                     on_step=show)
            if result["status"] == "needs_mode" and sys.stdin.isatty() and not args.no_ask:
                answer = input("> ").strip().lower()
                if answer in ("folk", "rap"):
                    result = await run_agent(prompt, llm, client, mode=answer,
                                             max_revisions=args.max_revisions, on_step=show)
            results.append({"prompt": prompt, "model": args.model, **result})
            if args.json:  # saved after every request, so a stopped run keeps its results
                args.json.parent.mkdir(parents=True, exist_ok=True)
                args.json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    llm.close()
    if args.json:
        print(f"Trace saved to {args.json}")
    return results


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # Romanian output, including Windows pipes
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompts", nargs="+", help="One or more requests, in Romanian.")
    parser.add_argument("--mode", choices=["folk", "rap"], help="Skip the mode router.")
    parser.add_argument("--model", choices=sorted(MODELS) + sorted(ADAPTERS) + sorted(API_MODELS),
                        default="qwen3-4b",
                        help="qwen3-4b (default, the project's SLM), qwen3-4b-qlora (fine-tuned SLM v1, "
                             "adapter in models/qwen3-4b-qlora-v1), gemma3-4b, or gemini (commercial baseline).")
    parser.add_argument("--adapter", type=Path,
                        help="LoRA adapter folder for qwen3-4b-qlora (default: models/qwen3-4b-qlora-v1).")
    parser.add_argument("--repetition-penalty", type=float,
                        help="Hugging Face repetition_penalty (e.g. 1.1 for Qwen3-4B / v1).")
    parser.add_argument("--gemini-model", default=API_MODELS["gemini"])
    parser.add_argument("--min-interval", type=float, default=5.0, help="Seconds between Gemini calls.")
    parser.add_argument("--retrieval", choices=["week11", "hybrid", "dense"], default="week11",
                        help="week11 = selected Week 11 hybrid (default); hybrid = E3 with reranker; dense = Week 8 baseline.")
    parser.add_argument("--max-revisions", type=int, default=MAX_REVISIONS)
    parser.add_argument("--dry-run", action="store_true", help="Fixed stand-in model: tests the loop without a GPU or key.")
    parser.add_argument("--json", type=Path, help="Save the full trace to this file.")
    parser.add_argument("--server-log", type=Path, default=Path("mcp_server.log"),
                        help="File for the MCP server's log output (default: %(default)s).")
    parser.add_argument("--no-ask", action="store_true",
                        help="Do not wait for an answer when the mode is unclear (for notebooks).")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
