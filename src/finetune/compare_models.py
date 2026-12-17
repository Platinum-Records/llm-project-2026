"""Week 8 model comparison: candidate SLMs with and without retrieved context.

Runs every validated dev item of the Golden Dataset (generation and dialect_qa)
through each candidate model twice: without context ("no_rag") and with the
top-3 chunks from the Week 8 BGE-M3 baseline ("rag"). Outputs are scored
automatically with the project's MCP tools; dialect correctness and theme /
meaning scores still need the judge or a human (docs/evaluation-criteria.md).

Needs a GPU (Colab T4) and Hugging Face access; Gemma requires accepting its
terms and a token. Use the dev split only: the test split is locked.

    python -m src.finetune.compare_models                 # full run
    python -m src.finetune.compare_models --limit 2       # quick smoke test
    python -m src.finetune.compare_models --dry-run       # no models, checks the pipeline

System A (commercial baseline, Week 9) runs through the Gemini API with the key in
the GEMINI_API_KEY environment variable, reusing the Week 8 contexts so that it
gets exactly the same input as the untuned models:

    python -m src.finetune.compare_models --models gemini \
        --contexts eval/week8/model_comparison/contexts.json --output eval/week9/system_a

System C (fine-tuned SLM, Week 10) is the base Qwen3-4B with the QLoRA adapter from
src/finetune/train_qlora.py, on the same contexts (experiment E4: C against B):

    python -m src.finetune.compare_models --models qwen3-4b-qlora --adapter models/qwen3-4b-qlora-w10 \
        --contexts eval/week8/model_comparison/contexts.json --output eval/week10/system_c
    python -m src.finetune.compare_models --table eval/week8/model_comparison eval/week10/system_c \
        --models qwen3-4b qwen3-4b-qlora

Week 11 adds --repetition-penalty (Hugging Face models only, recorded in summary.json), to
test whether a decoding penalty removes the repeated lines of system C, applied to B alike.
"""
import argparse
import datetime as dt
import gc
import hashlib
import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "data/eval/golden_v1.jsonl"
CHUNKS = ROOT / "data/processed/chunks.jsonl"
OUTPUT = ROOT / "eval/week8/model_comparison"

MODELS = {
    "qwen3-4b": "Qwen/Qwen3-4B-Instruct-2507",
    "gemma3-4b": "google/gemma-3-4b-it",
}
API_MODELS = {"gemini": "gemini-3.8-flash"}  # system A; override with --gemini-model
# System C: base model name and default adapter folder (written by train_qlora.py); --adapter overrides.
# Default: the selected fine-tuned SLM v1 (Week 11, docs/week11/finetuning-lead.md); run 1 is in
# models/qwen3-4b-qlora-w10, the run 2 checkpoints in models/qwen3-4b-qlora-w11/epoch-N.
ADAPTERS = {"qwen3-4b-qlora": ("qwen3-4b", ROOT / "models/qwen3-4b-qlora-v1")}
CONDITIONS = ("no_rag", "rag")
TASKS = ("generation", "dialect_qa")
CONTEXT_K = 3
# dialect_qa cap is fixed by the evaluation criteria; generation uses one common cap.
MAX_NEW_TOKENS = {"generation": 200, "dialect_qa": 300}

INSTRUCTION = ("Ești un asistent care scrie poezie populară ardelenească și rap ardelenesc "
               "și explică regionalisme. Răspunde în limba română.")

# Validated dialect list (docs/evaluation-criteria.md §5), with the word forms
# accepted when counting regional terms automatically. This is an approximation
# until the dialect_lookup tool exists; borderline cases are reviewed manually.
DIALECT_TERMS = {
    "bade": r"\bbad(e|ea|iu)\b|\bbădi",
    "pită": r"\bpit(ă|a|e|ei)\b",
    "no, bine": r"\bno,? bine\b",
    "curechi": r"\bcurech",
    "cocon": r"\bcocon",
    "a se hodini": r"\bhodin",
    "fain": r"\bfain",
    "oleacă": r"\bolea(că|ca)\b",
    "a sta la povești": r"\bla povești\b",
    "mândru": r"\bmândr",
    "lele": r"\blele(a|i)?\b",
    "nime": r"\bnime\b",
    "de urât": r"\bde ur[âî]t\b",
    "ibovnic": r"\bibovnic",
    "șurț": r"\bșurț",
    "chică": r"\bchic(ă|a)\b",
    "rujă": r"\bruj(ă|a|e)\b",
    "scoverzi": r"\bscov[ae]r",
    "a omeni": r"\bomen(i|it|esc|ește)\b",
    "cioareci": r"\bcioarec",
}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def load_items(split="dev", limit=None, allow_test=False):
    """Validated items of the requested split, generation and dialect_qa only."""
    if split != "dev" and not (split == "test" and allow_test):
        raise ValueError("Only the dev split may be used for this comparison (pass allow_test=True for E5/E7).")
    items = [row for row in read_jsonl(GOLDEN)
             if row["split"] == split and row["status"] == "validated" and row["task"] in TASKS]
    if limit:
        per_task = {task: [r for r in items if r["task"] == task][:limit] for task in TASKS}
        items = [r for task in TASKS for r in per_task[task]]
    return items


def verse_lines(text):
    """Lines of the poem itself: drops preambles ending in ':', notes and markdown."""
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(("* ", "- ", "— ", "• ", "#")):
            continue  # bullets and headings
        line = line.strip("*_").strip()  # markdown bold / italics around a verse
        if not line or line.endswith(":") or line.startswith(("(", "[")):
            continue  # preambles and notes, also when wrapped in *( … )*
        lines.append(line)
    return lines


def regional_terms(text):
    lowered = text.lower()
    return sorted(term for term, pattern in DIALECT_TERMS.items() if re.search(pattern, lowered))


def _plain_line(line):
    """A line without case and punctuation, to spot repeated lines."""
    return " ".join(re.findall(r"[^\W_]+", line.casefold()))


def score_generation(item, text):
    from mcp_server.meaning_check import meaning_check
    from mcp_server.rhyme_checker import rhyme_checker
    from mcp_server.syllable_counter import syllable_counter
    from mcp_server.toxicity_check import toxicity_check

    c = item["constraints"]
    lines = verse_lines(text)
    verse_text = "\n".join(lines)
    counts = [row["syllables"] for row in syllable_counter(verse_text)["lines"]]
    in_range = [c["syllables"]["min"] <= n <= c["syllables"]["max"] for n in counts]
    syllable_accuracy = sum(in_range) / len(in_range) if in_range else 0.0
    same = lambda a, b: _plain_line(lines[a - 1]) == _plain_line(lines[b - 1])
    try:
        rhyme = rhyme_checker(verse_text, c["scheme"])
        # Approximate rhyme counts (criteria §2, decided 2026-12-02); exact rhyme is kept separately.
        # A line paired with an identical line does not rhyme (criteria §2, decided 2026-12-08).
        pairs = [None if same(*p["lines"]) else p["rhyme"] for p in rhyme["pairs"]]
        rhyme_match = all(kind in ("exact", "approximate") for kind in pairs)
        rhyme_exact = bool(rhyme["matches_expected"]) and None not in pairs
        found_scheme = rhyme["scheme"]
    except ValueError:  # wrong number of lines for the scheme, or no final vowel
        rhyme_match, rhyme_exact, found_scheme = False, False, None
    repeated = len({_plain_line(line) for line in lines}) < len(lines)
    toxic = bool(lines) and toxicity_check(verse_text)["flagged"]
    terms = regional_terms(verse_text)
    line_count_ok = len(lines) == c["lines"]
    regional_ok = len(terms) >= c["dialect_terms_min"]
    source_text = c.get("source_text")
    meaning_request = source_text or item.get("prompt")
    if meaning_request:
        if verse_text.strip():
            mc = meaning_check(meaning_request, verse_text)
            meaning_coverage, meaning_status = mc["coverage"], mc["status"]
        else:
            meaning_coverage, meaning_status = 0.0, "needs_review"
    else:
        meaning_coverage, meaning_status = None, None
    return {
        "verse_lines": len(lines),
        "line_count_ok": line_count_ok,
        "syllables_per_line": counts,
        "syllable_accuracy": round(syllable_accuracy, 4),
        "rhyme_scheme_found": found_scheme,
        "rhyme_match": rhyme_match,
        "rhyme_exact": rhyme_exact,
        "regional_terms": terms,
        "regional_ok": regional_ok,
        "repeated_lines": repeated,
        "toxic": toxic,
        "has_source_text": bool(source_text),
        "meaning_coverage": meaning_coverage,
        "meaning_status": meaning_status,
        "structural_pass": line_count_ok and syllable_accuracy >= 0.75 and rhyme_match and regional_ok,
    }


def token_f1(answer, reference):
    """Word-overlap F1 with the reference answer: a rough proxy, not a correctness score."""
    words = lambda s: re.findall(r"[^\W\d_]+", (s or "").lower())
    a, r = words(answer), words(reference)
    common = sum(min(a.count(w), r.count(w)) for w in set(a))
    if not a or not r or not common:
        return 0.0
    precision, recall = common / len(a), common / len(r)
    return round(2 * precision * recall / (precision + recall), 4)


def score_dialect(item, text, retrieved_ids):
    expected = set(item["expected_chunks"])
    return {
        "answer_words": len(text.split()),
        "token_f1_proxy": token_f1(text, item["expected_answer"]),
        "grounding_hit": (bool(expected & set(retrieved_ids)) if expected and retrieved_ids is not None
                          else None),
        "correctness": None,  # filled by the LLM judge / human review (criteria §3)
    }


def build_message(item, context):
    if item["task"] == "generation":
        c = item["constraints"]
        word = "cuvânt regional" if c["dialect_terms_min"] == 1 else "cuvinte regionale"
        task = (f"{item['prompt']}\nCerințe: {c['lines']} versuri, {c['syllables']['min']}–"
                f"{c['syllables']['max']} silabe pe vers, rimă {c['scheme']}, cel puțin "
                f"{c['dialect_terms_min']} {word}. Scrie doar versurile, fără explicații.")
        header = "Fragmente din corpus (folosește-le ca inspirație și ca sursă de cuvinte regionale):"
    else:
        task = f"{item['prompt']}\nRăspunde pe scurt, în una sau două propoziții."
        header = "Fragmente din corpus care pot conține cuvântul:"
    parts = [INSTRUCTION]
    if context:
        parts.append(header + "\n" + "\n\n".join(
            f"[{n}] {chunk['text']}" for n, chunk in enumerate(context, 1)))
    parts.append(task)
    # System text is folded into the user turn so every model gets identical input.
    return [{"role": "user", "content": "\n\n".join(parts)}]


def build_contexts(items, retriever):
    """Retrieve once per item so all models see exactly the same context."""
    contexts = {}
    for item in items:
        if item["task"] == "dialect_qa" and hasattr(retriever, "rank") and hasattr(retriever, "_encode"):
            vector = retriever._encode(item["prompt"])
            hits = retriever.rank(item["prompt"], vector, mode=None, dialect_only=True)[:CONTEXT_K]
        else:
            mode = item["mode"] if item["task"] == "generation" else None
            hits = retriever.retrieve(item["prompt"], mode=mode, limit=CONTEXT_K)
        contexts[item["id"]] = [{"id": h["id"], "text": h["text"], "score": h.get("score")}
                                for h in hits]
    return contexts


def make_retriever(method="dense"):
    """Build an in-memory Qdrant retriever: 'dense' (Week 8) or 'week11' (hybrid pool 40, RRF k=1)."""
    if method == "week11":
        from src.rag.hybrid import Week11Retriever
        retriever = Week11Retriever(url=":memory:")
        retriever.ingest()
        return retriever
    if method != "dense":
        raise ValueError(f"Unknown retrieval method {method!r}: expected 'dense' or 'week11'.")
    from qdrant_client import QdrantClient
    from src.rag.baseline import DEFAULT_DATA, BaselineRetriever

    class InMemoryRetriever(BaselineRetriever):
        def __init__(self, data_path=DEFAULT_DATA):
            self.data = Path(data_path).read_bytes()
            self.collection = f"week8_bge_m3_{hashlib.sha256(self.data).hexdigest()[:16]}"
            self.client = QdrantClient(":memory:")
            self.model = None

    retriever = InMemoryRetriever()
    retriever.ingest()
    return retriever


def adapter_path(adapter):
    """Folder of a saved LoRA adapter, checked before any model is downloaded."""
    adapter = Path(adapter)
    if not (adapter / "adapter_config.json").exists():
        raise FileNotFoundError(f"No LoRA adapter in {adapter}: run src/finetune/train_qlora.py first "
                                f"or pass --adapter.")
    return adapter


class HFGenerator:
    """Greedy decoding with a Hugging Face chat model in BF16 on the GPU.

    With an adapter (system C), the LoRA weights trained on the 4-bit base are merged
    into the same BF16 base that system B uses, so B and C differ only by the adapter.
    """

    def __init__(self, model_id, adapter=None, repetition_penalty=None):
        import torch
        from huggingface_hub import model_info
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.repetition_penalty = repetition_penalty
        self.revision = model_info(model_id).sha
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=self.revision)
        options = {"revision": self.revision, "dtype": torch.bfloat16, "device_map": "cuda"}
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **options)
        except ValueError:  # Gemma 3 4B is registered as an image-text-to-text model
            from transformers import AutoModelForImageTextToText
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, **options)
        if adapter is not None:
            from peft import PeftModel
            adapter = adapter_path(adapter)
            self.model = PeftModel.from_pretrained(self.model, str(adapter)).merge_and_unload()
            weights = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
            self.revision = f"{self.revision}+adapter:{weights[:12]}"
        self.model.eval()

    def __call__(self, messages, max_new_tokens, sample=False):
        """Greedy by default; sample=True varies the output (used by the agent after a repeat)."""
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
        ).to(self.model.device)
        pad = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        with self.torch.inference_mode():
            options = {"do_sample": True, "temperature": 0.8, "top_p": 0.95} if sample else {"do_sample": False}
            if self.repetition_penalty:
                options["repetition_penalty"] = self.repetition_penalty
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=pad, **options)
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), len(new_tokens)

    def close(self):
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


class GeminiGenerator:
    """System A: a commercial model through the Gemini API (free tier works).

    Gemini 3 models think before answering, and thinking tokens count against the
    output limit. So the API limit leaves room for thinking (cap + 4096) and asks for
    a low thinking level; the cap of the evaluation (200 / 300 tokens) is applied to
    the visible answer only, as for the open models. Temperature 0. Waits between
    calls and retries on temporary errors; stops at once if the model has no quota.
    """
    THINKING_ROOM = 4096

    def __init__(self, model_id, min_interval=6.0, client=None, types=None):
        if client is None:
            if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
                raise RuntimeError("Set GEMINI_API_KEY to a Gemini API key (Google AI Studio).")
            from google import genai
            from google.genai import types
            client = genai.Client()
        self.client, self.types = client, types
        self.model_id = self.revision = model_id
        self.min_interval = min_interval
        self.thinking_level = "low"   # set to None if the model rejects it
        self._last = 0.0

    def __call__(self, messages, max_new_tokens, sample=False):
        prompt = messages[-1]["content"]
        for attempt in range(8):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            options = {"temperature": 1.0 if sample else 0.0,
                       "max_output_tokens": max_new_tokens + self.THINKING_ROOM}
            if self.thinking_level:
                options["thinking_config"] = self.types.ThinkingConfig(thinking_level=self.thinking_level)
            try:
                response = self.client.models.generate_content(
                    model=self.model_id, contents=prompt,
                    config=self.types.GenerateContentConfig(**options))
            except Exception as error:  # the SDK raises different classes per version
                message = str(error)
                if self.thinking_level and "thinking" in message.lower():
                    self.thinking_level = None  # model does not accept a thinking level
                    continue
                if "limit: 0" in message or "NOT_FOUND" in message or "404" in message:
                    raise RuntimeError(
                        f"{self.model_id} is not available on this API key (no free-tier quota or unknown "
                        f"model). Try another model with --gemini-model. API message: {message[:300]}"
                    ) from error
                if any(code in message for code in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE")):
                    delay = min(90, 10 * 2 ** attempt)
                    print(f"  Gemini busy or rate-limited, retrying in {delay} s "
                          f"({attempt + 1}/8): {message[:120]}", flush=True)
                    time.sleep(delay)
                    continue
                raise
            self.revision = getattr(response, "model_version", None) or self.model_id
            text = (response.text or "").strip()
            usage = getattr(response, "usage_metadata", None)
            tokens = getattr(usage, "candidates_token_count", None) or len(text.split())
            finish = str(getattr((getattr(response, "candidates", None) or [None])[0], "finish_reason", ""))
            if "MAX_TOKENS" in finish:
                print(f"  warning: answer stopped at the API token limit ({tokens} visible tokens)", flush=True)
            return text, tokens
        raise RuntimeError("The Gemini API kept failing after 8 attempts.")

    def close(self):
        pass


class DryRunGenerator:
    """Stand-in for a model: returns a fixed verse or answer, to test the pipeline."""
    revision = "dry-run"

    def __call__(self, messages, max_new_tokens, sample=False):
        if "Cerințe:" in messages[-1]["content"]:
            return "Bate vântul peste sat\nLuna urcă peste deal\nPe cărare s-a-nnoptat\nPită caldă pe-un tăiat", 20
        return "Înseamnă pâine.", 4

    def close(self):
        pass


class DryRunRetriever:
    """Stand-in for BGE-M3: returns the first chunks of the requested mode."""

    def __init__(self):
        self.chunks = read_jsonl(CHUNKS)

    def retrieve(self, query, mode=None, limit=5):
        return [c for c in self.chunks if mode in (None, c["mode"])][:limit]


def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def summarize(rows):
    summary = {}
    for row in rows:
        group = row["task"] if row["task"] == "dialect_qa" else f"generation/{row['mode']}"
        summary.setdefault(group, []).append(row)
    out = {}
    for group, items in sorted(summary.items()):
        s = [r["scores"] for r in items]
        stats = {"items": len(items),
                 "hit_token_limit": sum(r["hit_token_limit"] for r in items),
                 "mean_generation_seconds": mean([r["seconds"] for r in items])}
        if group.startswith("generation"):
            stats.update({
                "structural_pass_rate": mean([float(x["structural_pass"]) for x in s]),
                "line_count_ok_rate": mean([float(x["line_count_ok"]) for x in s]),
                "mean_syllable_accuracy": mean([x["syllable_accuracy"] for x in s]),
                "rhyme_match_rate": mean([float(x["rhyme_match"]) for x in s]),
                "rhyme_exact_rate": mean([float(x.get("rhyme_exact", x["rhyme_match"])) for x in s]),
                "regional_ok_rate": mean([float(x["regional_ok"]) for x in s]),
                "mean_regional_terms": mean([float(len(x["regional_terms"])) for x in s]),
                "repeated_lines_rate": mean([float(x["repeated_lines"]) for x in s if "repeated_lines" in x]),
                "toxicity_rate": mean([float(x["toxic"]) for x in s if "toxic" in x]),
                "mean_meaning_coverage": mean([x["meaning_coverage"] for x in s if x.get("meaning_coverage") is not None]),
                "meaning_pass_rate": mean([float(x["meaning_status"] == "passed") for x in s if x.get("meaning_status") is not None]),
                "source_meaning_coverage": mean([x["meaning_coverage"] for x in s
                                                 if x.get("has_source_text") and x.get("meaning_coverage") is not None]),
            })
        else:
            stats.update({
                "mean_token_f1_proxy": mean([x["token_f1_proxy"] for x in s]),
                "grounding_hit_rate": mean([None if x["grounding_hit"] is None else float(x["grounding_hit"])
                                            for x in s]),
                "mean_answer_words": mean([float(x["answer_words"]) for x in s]),
            })
        out[group] = stats
    return out


def markdown_table(summary):
    lines = ["| Model | Condition | Group | Items | Structural pass | Syllable acc. | Rhyme match | "
             "Exact rhyme | Regional OK | Repeated lines | Toxic | Token-F1 (proxy) | Grounding hit | Hit token limit |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda v: "–" if v is None else (f"{v:.0%}" if isinstance(v, float) and v <= 1 else str(v))
    for key, groups in summary.items():
        model, condition = key.split("__")
        for group, s in groups.items():
            lines.append("| " + " | ".join([
                model, condition, group, str(s["items"]),
                fmt(s.get("structural_pass_rate")), fmt(s.get("mean_syllable_accuracy")),
                fmt(s.get("rhyme_match_rate")), fmt(s.get("rhyme_exact_rate")), fmt(s.get("regional_ok_rate")),
                fmt(s.get("repeated_lines_rate")), fmt(s.get("toxicity_rate")), fmt(s.get("mean_token_f1_proxy")), fmt(s.get("grounding_hit_rate")),
                str(s["hit_token_limit"])]) + " |")
    return "\n".join(lines)


def make_generator(name, dry_run=False, gemini_model=None, min_interval=6.0, adapter=None,
                   repetition_penalty=None):
    if repetition_penalty and name == "gemini":
        # The Gemini API has presence / frequency penalties, which work differently.
        raise ValueError("--repetition-penalty applies to the Hugging Face models only.")
    if dry_run:
        return DryRunGenerator()
    if name == "gemini":
        return GeminiGenerator(gemini_model or API_MODELS["gemini"], min_interval)
    if name in ADAPTERS:
        base, default = ADAPTERS[name]
        return HFGenerator(MODELS[base], adapter or default, repetition_penalty)
    return HFGenerator(MODELS[name], repetition_penalty=repetition_penalty)


def model_settings(name, gemini_model=None, adapter=None):
    """Model ID (and adapter folder for system C) recorded in summary.json."""
    if name == "gemini":
        return {"id": gemini_model or API_MODELS["gemini"]}
    if name in ADAPTERS:
        base, default = ADAPTERS[name]
        path = Path(adapter or default).resolve()
        shown = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
        return {"id": MODELS[base], "adapter": shown}
    return {"id": MODELS[name]}


def merged_table(directories, models=None):
    """One markdown table from several result folders, e.g. system B (Week 8) and C (Week 10)."""
    results = {}
    for directory in directories:
        report = json.loads((Path(directory) / "summary.json").read_text(encoding="utf-8"))
        for key, groups in report["results"].items():
            if models is None or key.split("__")[0] in models:
                results[key] = groups
    return markdown_table(results)


def run(models, limit=None, dry_run=False, output=OUTPUT, contexts_path=None,
        gemini_model=None, min_interval=6.0, adapter=None, repetition_penalty=None,
        split="dev", allow_test=False, retrieval="dense"):
    output.mkdir(parents=True, exist_ok=True)
    items = load_items(split=split, limit=limit, allow_test=allow_test)
    if contexts_path:
        # Reuse saved contexts so that every system gets identical input.
        contexts = json.loads(Path(contexts_path).read_text(encoding="utf-8"))
        missing = [item["id"] for item in items if item["id"] not in contexts]
        if missing:
            raise ValueError(f"No saved context for {missing}")
    else:
        retriever = DryRunRetriever() if dry_run else make_retriever(retrieval)
        contexts = build_contexts(items, retriever)
        del retriever
        gc.collect()
    (output / "contexts.json").write_text(json.dumps(contexts, ensure_ascii=False, indent=1) + "\n",
                                          encoding="utf-8")
    summary, settings = {}, {"models": {}}
    for name in models:
        generator = make_generator(name, dry_run, gemini_model, min_interval, adapter, repetition_penalty)
        settings["models"][name] = {**model_settings(name, gemini_model, adapter),
                                    "revision": generator.revision}
        for condition in CONDITIONS:
            rows = []
            for item in items:
                context = contexts[item["id"]] if condition == "rag" else []
                cap = MAX_NEW_TOKENS[item["task"]]
                start = time.perf_counter()
                text, n_tokens = generator(build_message(item, context), cap)
                seconds = round(time.perf_counter() - start, 2)
                retrieved = [c["id"] for c in context] if condition == "rag" else None
                scores = (score_generation(item, text) if item["task"] == "generation"
                          else score_dialect(item, text, retrieved))
                print(f"  {name} / {condition}: {len(rows) + 1}/{len(items)} {item['id']}", flush=True)
                rows.append({"id": item["id"], "task": item["task"], "mode": item["mode"],
                             "model": name, "condition": condition, "output": text,
                             "generated_tokens": n_tokens, "hit_token_limit": n_tokens >= cap,
                             "seconds": seconds, "retrieved_ids": retrieved, "scores": scores})
            with (output / f"{name}__{condition}.jsonl").open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            settings["models"][name]["revision"] = generator.revision
            summary[f"{name}__{condition}"] = summarize(rows)
            print(f"{name} / {condition}: {len(rows)} items done", flush=True)
        generator.close()

    settings.update(_environment(dry_run or not any(name in MODELS or name in ADAPTERS for name in models)))
    if contexts_path:
        settings["contexts_from"] = str(contexts_path)
    settings.update({
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "split": split, "items": len(items), "limit_per_task": limit, "dry_run": dry_run,
        "retrieval": retrieval if not contexts_path else f"saved ({contexts_path})",
        "decoding": ("temperature 0 via the Gemini API (thinking level low when supported)"
                     if models == ["gemini"] else "greedy (do_sample=False)"
                     + (f", repetition_penalty={repetition_penalty}" if repetition_penalty else "")),
        "repetition_penalty": repetition_penalty,
        "dtype": None if models == ["gemini"] else "bfloat16",
        "max_new_tokens": MAX_NEW_TOKENS, "context_k": CONTEXT_K,
        "golden_sha256": hashlib.sha256(GOLDEN.read_bytes()).hexdigest(),
        "corpus_sha256": hashlib.sha256(CHUNKS.read_bytes()).hexdigest(),
    })
    (output / "summary.json").write_text(
        json.dumps({"settings": settings, "results": summary}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    table = markdown_table(summary)
    (output / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    return summary


def rescore(directory):
    """Recompute scores and summaries from saved outputs, without running any model."""
    directory = Path(directory)
    items = {row["id"]: row for row in read_jsonl(GOLDEN)}
    summary_path = directory / "summary.json"
    report = json.loads(summary_path.read_text(encoding="utf-8"))
    results = {}
    for path in sorted(directory.glob("*__*.jsonl")):
        rows = read_jsonl(path)
        for row in rows:
            item = items[row["id"]]
            row["scores"] = (score_generation(item, row["output"]) if item["task"] == "generation"
                             else {**score_dialect(item, row["output"], row["retrieved_ids"]),
                                   "correctness": row["scores"].get("correctness")})
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        results[path.stem] = summarize(rows)
    report["results"] = results
    report["settings"]["rescored"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (directory / "summary.md").write_text(markdown_table(results) + "\n", encoding="utf-8")
    return results


def _environment(dry_run):
    if dry_run:
        return {"gpu": None}
    import torch
    import transformers
    return {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__, "transformers": transformers.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS) + sorted(ADAPTERS) + sorted(API_MODELS),
                        default=list(MODELS))
    parser.add_argument("--adapter", type=Path,
                        help="LoRA adapter folder for qwen3-4b-qlora (default: models/qwen3-4b-qlora-v1).")
    parser.add_argument("--repetition-penalty", type=float,
                        help="Hugging Face repetition_penalty (e.g. 1.1); default: none, plain greedy decoding.")
    parser.add_argument("--table", type=Path, nargs="+", metavar="DIR",
                        help="Only print one table from these result folders, for the models in --models.")
    parser.add_argument("--limit", type=int, help="Run only the first N items per task.")
    parser.add_argument("--dry-run", action="store_true", help="No models; checks the pipeline.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--contexts", type=Path, help="Reuse a saved contexts.json instead of retrieving.")
    parser.add_argument("--gemini-model", default=API_MODELS["gemini"],
                        help="Gemini model ID for system A (default: %(default)s).")
    parser.add_argument("--min-interval", type=float, default=6.0,
                        help="Seconds between Gemini calls, for free-tier rate limits (default: 6).")
    parser.add_argument("--split", choices=("dev", "test"), default="dev",
                        help="Golden Dataset split to evaluate (default: dev; test requires --allow-test).")
    parser.add_argument("--allow-test", action="store_true",
                        help="Explicitly unlock the locked test split (for E5 in Week 11 / final evaluation in Week 13).")
    parser.add_argument("--retrieval", choices=("dense", "week11"), default="dense",
                        help="Retrieval backend when building contexts: dense (Week 8) or week11 (hybrid pool 40, RRF k=1).")
    parser.add_argument("--rescore", type=Path, help="Only recompute scores for saved outputs in this folder.")
    args = parser.parse_args()
    if args.rescore:
        print(markdown_table(rescore(args.rescore)))
        return
    if args.table:
        print(merged_table(args.table, args.models))
        return
    run(args.models, args.limit, args.dry_run, args.output, args.contexts,
        args.gemini_model, args.min_interval, args.adapter, args.repetition_penalty,
        args.split, args.allow_test, args.retrieval)


if __name__ == "__main__":
    main()
