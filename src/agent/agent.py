"""Week 9 agent loop: mode router -> retrieve -> draft -> check -> revise (at most 3 times).

The agent talks to the project's MCP server (mcp_server/server.py), discovers its
tools and calls retrieval, structure, toxicity, dialect and meaning checks through
MCP. Week 11 adds reviewed glossary evidence and a lexical topic-drift check.
If the best draft is toxic or has unsupported detected dialect definitions, the
result is "blocked" and no final text is returned. Ingestion is discovered but
never invoked automatically by a generation request.
The language model is pluggable: any callable ``llm(messages, max_new_tokens) ->
(text, tokens)``, such as the generators in src/finetune/compare_models.py.
See docs/week9/agent.md.
"""
import re

from src.finetune.compare_models import build_message, verse_lines, regional_terms
from src.agent.grounding import definition_claims, supports_definition

REQUIRED_TOOLS = {"retrieve_context", "syllable_counter", "rhyme_checker", "toxicity_check",
                  "dialect_lookup", "meaning_check", "ingest_dataset"}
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


async def check_grounding(client, text):
    claims = definition_claims(text)
    terms = sorted(set(regional_terms(text)) | {claim["term"] for claim in claims})
    evidence, errors = {}, {}
    for term in terms:
        try:
            evidence[term] = (await call_tool(client, "dialect_lookup", {"term": term}))["entries"]
        except Exception as error:
            evidence[term] = []
            errors[term] = str(error)
    for claim in claims:
        claim["evidence_ids"] = supports_definition(claim["definition"], evidence[claim["term"]])
        claim["allowed_definitions"] = [{"id": row["id"], "text": row["text"]}
                                        for row in evidence[claim["term"]]]
    return {"grounded": all(claim["evidence_ids"] for claim in claims), "claims": claims,
            "supported_terms": [term for term in terms if evidence[term]],
            "unverified_terms": [term for term in terms if not evidence[term]], "errors": errors}


async def check_draft(client, text, constraints, request=None):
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
    # Inspect the raw response too: an explanatory note removed by verse_lines
    # must not conceal an unsupported factual claim.
    grounding = await check_grounding(client, text)
    for claim in grounding["claims"]:
        if not claim["evidence_ids"]:
            problems.append(f"Afirmația despre „{claim['term']}” nu este susținută de glosarul aprobat. "
                            "Elimină definiția sau folosește numai sensul documentat.")
            for entry in claim["allowed_definitions"]:
                problems.append(f"Sursă aprobată [{entry['id']}]: {entry['text']}")
    meaning = None
    if request and text.strip():
        try:
            meaning = await call_tool(client, "meaning_check", {"request": request, "text": text})
        except Exception as error:
            meaning = {"status": "needs_review", "missing": [], "error": str(error)}
        if meaning["status"] != "passed":
            missing = ", ".join(meaning["missing"])
            problems.append("Verifică păstrarea temei cerute" + (f" (repere lipsă: {missing})" if missing else "")
                            + "; verificarea lexicală cere revizuire.")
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
        if rhyme and not rhyme["approximate_match"]:
            # Approximate rhyme is accepted (criteria §2); only pairs without any rhyme get feedback.
            endings = {row["line_number"]: row["ending"] for row in rhyme["lines"]}
            for pair in rhyme["pairs"]:
                if pair["rhyme"] == "none":
                    a, b = pair["lines"]
                    first, second = pair["words"]
                    problems.append(f"Versurile {a} și {b} trebuie să rimeze (acum se termină în „{first}” și "
                                    f"„{second}”); de exemplu, versul {b} se poate termina cu un cuvânt "
                                    f"în „-{endings[a]}”, ca „{first}”.")
    toxic = False
    if lines:
        toxicity = await call_tool(client, "toxicity_check", {"text": "\n".join(lines)})
        toxic = toxicity["flagged"]
        if toxic:
            words = ", ".join(sorted({m["term"] for m in toxicity["matches"] if m["severity"] == "severe"}))
            problems.insert(0, f"Strofa conține limbaj nepotrivit ({words}); rescrie-o fără el.")
    in_range = [low <= c <= high for c in counts]
    accuracy = sum(in_range) / len(in_range) if in_range else 0.0
    rhyme_ok = bool(rhyme and rhyme["approximate_match"])
    # A draft passing both safety checks ranks above one failing either check.
    return {"verse": "\n".join(lines), "syllables": counts, "rhyme_scheme": rhyme and rhyme["scheme"],
            "problems": problems, "toxic": toxic, "grounding": grounding, "meaning": meaning,
            "score": (not toxic and grounding["grounded"], not toxic, grounding["grounded"],
                      bool(meaning and meaning["status"] == "passed"),
                      len(lines) == wanted, rhyme_ok, round(accuracy, 4))}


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
    seen = []          # verses already produced, to detect a stalled revision
    sample = False     # after a repeated draft, revisions are sampled instead of greedy
    stopped = False
    for round_ in range(max_revisions + 1):
        text, _ = llm(messages, MAX_NEW_TOKENS, sample=sample)
        report = await check_draft(client, text, rules, request=prompt)
        repeated = report["verse"] in seen
        seen.append(report["verse"])
        step("draft" if round_ == 0 else "revision", round=round_, text=report["verse"] or text,
             syllables=report["syllables"], rhyme_scheme=report["rhyme_scheme"], problems=report["problems"],
             repeated=repeated, sampled=sample, meaning=report["meaning"], grounding=report["grounding"])
        if best is None or report["score"] > best[1]["score"]:
            best = (text, report, round_)
        if not report["problems"] or round_ == max_revisions:
            break
        if repeated:
            if sample:  # a varied revision repeated too: no progress, stop early
                stopped = True
                step("stop", reason="no_progress", round=round_)
                break
            sample = True
        messages = revision_message(item, context, report["verse"] or text, report["problems"])
    text, report, chosen = best
    status = "blocked" if report["toxic"] or not report["grounding"]["grounded"] else "passed" if not report["problems"] else "best_effort"
    step("final", status=status, chosen_round=chosen)
    if status == "blocked":  # guardrail: never return a flagged verse
        return {"status": status, "mode": mode, "text": None, "raw_text": None, "drafts": round_ + 1,
                "chosen_round": chosen, "stopped_early": stopped, "problems": report["problems"],
                "grounding": report["grounding"], "meaning": report["meaning"],
                "context_ids": [c["id"] for c in context], "constraints": rules, "trace": trace}
    return {"status": status, "mode": mode, "text": report["verse"] or text, "raw_text": text,
            "drafts": round_ + 1, "chosen_round": chosen, "stopped_early": stopped, "problems": report["problems"],
            "grounding": report["grounding"], "meaning": report["meaning"],
            "context_ids": [c["id"] for c in context], "constraints": rules, "trace": trace}
