"""Week 9 agent loop: mode router -> retrieve -> draft -> check -> revise (at most 3 times).

The agent talks to the project's MCP server (mcp_server/server.py), discovers its
tools and calls retrieve_context, syllable_counter and rhyme_checker through MCP.
The language model is pluggable: any callable ``llm(messages, max_new_tokens) ->
(text, tokens)``, such as the generators in src/finetune/compare_models.py.
See docs/week9/agent.md.
"""
import re

from src.finetune.compare_models import build_message, verse_lines

REQUIRED_TOOLS = {"retrieve_context", "syllable_counter", "rhyme_checker"}
# Default constraints per mode: the same targets as the Golden Dataset (data/eval/README.md).
DEFAULTS = {
    "folk": {"lines": 4, "syllables": {"min": 7, "max": 8}, "scheme": "AABB", "dialect_terms_min": 2},
    "rap": {"lines": 4, "syllables": {"min": 12, "max": 16}, "scheme": "AABB", "dialect_terms_min": 1},
}
MAX_REVISIONS = 3
CONTEXT_K = 3
MAX_NEW_TOKENS = 200
CLARIFY = "Vrei o poezie populară (folk) sau o strofă de rap? Alege folk sau rap."

RAP_PATTERNS = (r"\brap\b", r"\bhip[- ]?hop\b", r"\bfreestyle\b", r"\bbeat\b")
FOLK_PATTERNS = (r"\bpopular", r"\bfolk\b", r"\bdoin", r"\bstrigătur", r"\bbalad", r"\bcolind",
                 r"\bcântec de leagăn\b")


class ToolError(RuntimeError):
    """An MCP tool returned an error result."""


def detect_mode(prompt):
    """'folk' or 'rap' from keywords in the prompt; None when unclear or both."""
    text = prompt.lower()
    rap = any(re.search(p, text) for p in RAP_PATTERNS)
    folk = any(re.search(p, text) for p in FOLK_PATTERNS)
    if rap != folk:
        return "rap" if rap else "folk"
    return None


async def call_tool(client, name, arguments):
    result = await client.call_tool(name, arguments)
    if result.is_error:
        message = " ".join(getattr(c, "text", "") for c in result.content or [])
        raise ToolError(f"{name}: {message.strip() or 'tool error'}")
    return result.structured_content


async def check_draft(client, text, constraints):
    """Run the MCP checks on a draft and turn failures into Romanian feedback."""
    lines = verse_lines(text)
    wanted = constraints["lines"]
    low, high = constraints["syllables"]["min"], constraints["syllables"]["max"]
    scheme = constraints["scheme"]
    counts = []
    if lines:
        counts = [row["syllables"] for row in
                  (await call_tool(client, "syllable_counter", {"text": "\n".join(lines)}))["lines"]]
    problems = []
    if len(lines) != wanted:
        problems.append(f"Strofa are {len(lines)} versuri; trebuie exact {wanted}.")
    for number, count in enumerate(counts, 1):
        if not low <= count <= high:
            problems.append(f"Versul {number} are {count} silabe; trebuie {low}–{high}.")
    rhyme = None
    if len(lines) == len(scheme):
        try:
            rhyme = await call_tool(client, "rhyme_checker", {"text": "\n".join(lines), "expected_scheme": scheme})
        except ToolError as error:
            problems.append(f"Rima nu a putut fi verificată ({error}).")
        if rhyme and not rhyme["matches_expected"]:
            words = [row["word"] for row in rhyme["lines"]]
            groups = [row["group"] for row in rhyme["lines"]]
            for letter in dict.fromkeys(scheme):
                positions = [i for i, c in enumerate(scheme) if c == letter]
                for a, b in zip(positions, positions[1:]):
                    if groups[a] != groups[b]:
                        problems.append(f"Versurile {a + 1} și {b + 1} trebuie să rimeze "
                                        f"(acum se termină în „{words[a]}” și „{words[b]}”).")
            if not any(p.startswith("Versurile") for p in problems):
                problems.append(f"Schema rimei este {rhyme['scheme']}; trebuie {scheme}.")
    in_range = [low <= c <= high for c in counts]
    accuracy = sum(in_range) / len(in_range) if in_range else 0.0
    rhyme_ok = bool(rhyme and rhyme["matches_expected"])
    return {"verse": "\n".join(lines), "syllables": counts, "rhyme_scheme": rhyme and rhyme["scheme"],
            "problems": problems, "score": (len(lines) == wanted, rhyme_ok, round(accuracy, 4))}


def revision_message(item, context, draft, problems):
    base = build_message(item, context)[0]["content"]
    feedback = "\n".join(f"- {p}" for p in problems)
    return [{"role": "user", "content": (
        f"{base}\n\nVarianta ta anterioară:\n{draft}\n\nProbleme găsite la verificare:\n{feedback}\n\n"
        "Rescrie strofa corectând aceste probleme și păstrând tema. Scrie doar versurile, fără explicații.")}]


async def run_agent(prompt, llm, client, mode=None, constraints=None,
                    max_revisions=MAX_REVISIONS, on_step=None):
    """Run the loop for one prompt. Returns the result and a trace of every step."""
    trace = []

    def step(kind, **data):
        trace.append({"step": kind, **data})
        if on_step:
            on_step(kind, data)

    chosen_by = "given" if mode else "detected"
    mode = mode or detect_mode(prompt)
    if mode not in DEFAULTS:
        step("clarify", question=CLARIFY)
        return {"status": "needs_mode", "question": CLARIFY, "trace": trace}
    step("route", mode=mode, how=chosen_by)

    tools = {tool.name for tool in (await client.list_tools()).tools}
    missing = REQUIRED_TOOLS - tools
    if missing:
        raise RuntimeError(f"The MCP server lacks the tools {sorted(missing)}")
    step("tools", available=sorted(tools))

    try:
        context = (await call_tool(client, "retrieve_context",
                                   {"query": prompt, "mode": mode, "limit": CONTEXT_K}))["chunks"]
        step("retrieve", ids=[c["id"] for c in context])
    except Exception as error:  # the agent still writes, without context
        context = []
        step("retrieve", ids=[], error=str(error))

    rules = {**DEFAULTS[mode], **(constraints or {})}
    item = {"task": "generation", "prompt": prompt, "constraints": rules}
    messages = build_message(item, context)
    best = None
    for round_ in range(max_revisions + 1):
        text, _ = llm(messages, MAX_NEW_TOKENS)
        report = await check_draft(client, text, rules)
        step("draft" if round_ == 0 else "revision", round=round_, text=report["verse"] or text,
             syllables=report["syllables"], rhyme_scheme=report["rhyme_scheme"], problems=report["problems"])
        if best is None or report["score"] > best[1]["score"]:
            best = (text, report, round_)
        if not report["problems"] or round_ == max_revisions:
            break
        messages = revision_message(item, context, report["verse"] or text, report["problems"])
    text, report, chosen = best
    status = "passed" if not report["problems"] else "best_effort"
    step("final", status=status, chosen_round=chosen)
    return {"status": status, "mode": mode, "text": report["verse"] or text, "raw_text": text,
            "drafts": round_ + 1, "chosen_round": chosen, "problems": report["problems"],
            "context_ids": [c["id"] for c in context], "constraints": rules, "trace": trace}
