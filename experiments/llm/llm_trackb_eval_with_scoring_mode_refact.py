# llm_trackb_eval_with_scoring_mode_refact.py
"""Evaluate LLM-based tail prediction on a biomedical KnowledgeGraph.

This script evaluates a `KnowledgeGraph` (a `networkx.MultiDiGraph` wrapper) on Track-B
tail prediction using either:
1) `logprobs`: score candidates by the model's top-logprobs for the *first* generated token
   (a single letter A-T).
2) `listwise`: ask the model to output a full JSON ranking over letters A-T.

KG conventions implemented:
- Edge relation label: `data["type"]`
- Edge split label: `data["split"]` in {"train", "val", "test"}
- Nodes: `tuple[str, str]` i.e., `(name, type)`

Outputs:
- JSONL with per-example records.
- CSV with aggregated metrics per `(relation, regime, condition)`.
- JSONL with one canonical candidate/context export per `(qid, regime)`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from collections.abc import Iterable, Mapping, MutableSequence, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, cast

import openai
from knowledge_graph import KnowledgeGraph
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from tqdm import tqdm

if TYPE_CHECKING:
    from langchain_core.messages import AIMessage

NodeId: TypeAlias = tuple[str, str]
Triple: TypeAlias = tuple[NodeId, str, NodeId]
JsonObject: TypeAlias = dict[str, object]
LogprobEntry: TypeAlias = dict[str, object]
ScoringMode: TypeAlias = Literal["logprobs", "listwise"]

N_CANDIDATES: Final[int] = 20
N_NEGATIVES: Final[int] = N_CANDIDATES - 1
LETTERS_20: Final[list[str]] = list("ABCDEFGHIJKLMNOPQRST")  # A..T
LETTER_RE: Final[re.Pattern[str]] = re.compile(r"\b([A-T])\b")
DEFAULT_FLOOR_LOGPROB: Final[float] = -100.0
TOP_LOGPROBS: Final[int] = 20
HITS_AT_VALUES: Final[tuple[int, int, int]] = (1, 3, 10)
MAX_RETRIES: Final[int] = 3
RETRY_BASE_WAIT: Final[float] = 2.0
RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
# Per-request wall-clock timeout (seconds) for a single LLM call. Without this,
# a dead/half-open socket blocks the run indefinitely (the retry loop only sees
# HTTP error responses, never a hung connection).
DEFAULT_REQUEST_TIMEOUT: Final[float] = 180.0

LISTWISE_SYSTEM_PROMPT: Final[
    str
] = """You are a biomedical KG link prediction reranker.
Use ONLY the provided Relation Definition, Entity listings, and KG Context (training facts only).
Do not use outside knowledge.
Return valid JSON ONLY, matching exactly this schema:
{{"ranking":["A","B",...,"T"],"choice":"A","confidence":0.0}}
Rules:
- "ranking" must include every letter A..T exactly once (a permutation of 20 items).
- "choice" must equal ranking[0].
- "confidence" must be a number between 0 and 1.
- Output JSON only. No extra keys. No explanation.
"""

# Prompt-instruction variants for the listwise interface. "strict" is the
# historical prompt above, byte for byte. "neutral" drops the two sentences that
# forbid outside knowledge and says nothing either way; "permissive" replaces
# them with an explicit allowance. Schema and rules are unchanged in all three.
_STRICT_INSTRUCTION_LINES: Final[str] = (
    "Use ONLY the provided Relation Definition, Entity listings, and KG Context "
    "(training facts only).\n"
    "Do not use outside knowledge.\n"
)
LISTWISE_SYSTEM_PROMPT_NEUTRAL: Final[str] = LISTWISE_SYSTEM_PROMPT.replace(
    _STRICT_INSTRUCTION_LINES, ""
)
LISTWISE_SYSTEM_PROMPT_PERMISSIVE: Final[str] = LISTWISE_SYSTEM_PROMPT.replace(
    _STRICT_INSTRUCTION_LINES,
    "Use the provided Relation Definition, Entity listings, and KG Context "
    "(training facts only), together with any relevant knowledge you have.\n",
)
SYSTEM_PROMPT_VARIANTS: Final[dict[str, str]] = {
    "strict": LISTWISE_SYSTEM_PROMPT,
    "neutral": LISTWISE_SYSTEM_PROMPT_NEUTRAL,
    "permissive": LISTWISE_SYSTEM_PROMPT_PERMISSIVE,
}


def listwise_system_prompt(variant: str) -> str:
    """Return the listwise system prompt for a named instruction variant."""
    try:
        return SYSTEM_PROMPT_VARIANTS[variant]
    except KeyError as err:
        msg = f"Unknown system prompt variant: {variant!r}"
        raise ValueError(msg) from err


SYSTEM_PROMPT: Final[
    str
] = """You are a biomedical knowledge graph link prediction classifier.
You will receive a query of the form (head, relation, ?), a relation definition, optional 1-hop KG context (training/observed facts only), and 20 candidate tail entities labeled A-T.
Rules:
- Use ONLY the text in the prompt (relation definition, entity listings, and KG context if provided).
- Do NOT use any outside knowledge or memory.
- Output must be exactly ONE capital letter from A to T.
- Output must contain NO spaces, NO punctuation, and NO additional text.
- The first character of your output must be the letter.
OUTPUT FORMAT (hard constraint):
- Line 1: exactly one capital letter from A to T.
- Do not write any other characters on line 1.
"""


class MissingApiKeyError(ValueError):
    """Raise when no API key is provided via CLI or environment variables."""

    def __init__(self) -> None:
        super().__init__("Missing API key.")


class CandidateSamplingError(RuntimeError):
    """Raise when candidate sampling fails."""


class InsufficientNegativePoolError(CandidateSamplingError):
    """Raise when there are not enough negatives to form a 20-way candidate
    set."""

    def __init__(self, *, required: int, available: int) -> None:
        super().__init__("Insufficient negative pool.")
        self.required = required
        self.available = available


class DeterministicRng:
    """Provide deterministic pseudo-random operations without using
    `random.Random`."""

    def __init__(self, seed: bytes) -> None:
        """Initialize the RNG with a seed."""
        self._seed = seed
        self._counter = 0
        self._buffer = b""

    def _refill(self) -> None:
        """Refill the internal byte buffer."""
        ctr = self._counter.to_bytes(8, byteorder="big", signed=False)
        self._buffer = hashlib.sha256(self._seed + ctr).digest()
        self._counter += 1

    def randbelow(self, n: int) -> int:
        """Return a uniform random integer in `[0, n)`."""
        if n <= 0:
            msg = "n must be positive."
            raise ValueError(msg)
        limit = (1 << 64) - ((1 << 64) % n)
        while True:
            x = self._rand_u64()
            if x < limit:
                return x % n

    def _rand_u64(self) -> int:
        """Return an unsigned 64-bit integer."""
        needed = 8
        out = b""
        while len(out) < needed:
            if not self._buffer:
                self._refill()
            take = min(needed - len(out), len(self._buffer))
            out += self._buffer[:take]
            self._buffer = self._buffer[take:]
        return int.from_bytes(out, byteorder="big", signed=False)

    def shuffle(self, seq: MutableSequence[object]) -> None:
        """Shuffle a mutable sequence in-place (Fisher-Yates)."""
        for i in range(len(seq) - 1, 0, -1):
            j = self.randbelow(i + 1)
            seq[i], seq[j] = seq[j], seq[i]

    def choice(self, seq: Sequence[object]) -> object:
        """Return a random element from a non-empty sequence."""
        if not seq:
            msg = "Cannot choose from an empty sequence."
            raise ValueError(msg)
        idx = self.randbelow(len(seq))
        return seq[idx]

    def sample(self, seq: Sequence[object], k: int) -> list[object]:
        """Return `k` unique elements sampled without replacement."""
        if k < 0:
            msg = "k must be non-negative."
            raise ValueError(msg)
        if k > len(seq):
            msg = "k must be <= len(seq)."
            raise ValueError(msg)
        pool: list[object] = list(seq)
        self.shuffle(pool)
        return pool[:k]


def seed_bytes(*parts: object) -> bytes:
    """Derive a deterministic seed from arbitrary parts."""
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"|")
    return h.digest()


def _ts() -> str:
    """Return a compact UTC timestamp for structured log lines."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _extract_reasoning_tokens(usage: object) -> int:
    """Extract reasoning_tokens from a usage dict, returning 0 if absent."""
    if not isinstance(usage, Mapping):
        return 0
    tok = usage.get("token_usage", usage)
    if not isinstance(tok, Mapping):
        return 0
    det = tok.get("completion_tokens_details", {})
    if not isinstance(det, Mapping):
        return 0
    rt = det.get("reasoning_tokens")
    return int(rt) if isinstance(rt, int) else 0


@dataclass(frozen=True)
class EvalCondition:
    """Define an evaluation condition for names/placeholders and context
    usage."""

    name: str
    use_placeholders: bool
    use_context: bool
    # When True, every entity in a context block is rendered as a placeholder,
    # not only the block's centre. False reproduces the historical rendering
    # byte for byte (neighbours keep their canonical names).
    mask_neighbours: bool = False


COND_NAME_NOCTX: Final[EvalCondition] = EvalCondition(
    "NAME_NOCTX", use_placeholders=False, use_context=False
)
COND_NAME_1HOPCTX: Final[EvalCondition] = EvalCondition(
    "NAME_1HOPCTX", use_placeholders=False, use_context=True
)
COND_PH_1HOPCTX: Final[EvalCondition] = EvalCondition(
    "PH_1HOPCTX", use_placeholders=True, use_context=True
)
COND_PH_NOCTX: Final[EvalCondition] = EvalCondition(
    "PH_NOCTX", use_placeholders=True, use_context=False
)
# Fully masked context: head, candidates and both endpoints of every context
# edge are placeholders; relation labels and entity types remain. Not part of
# the default four-condition run; select it explicitly with --conditions.
COND_PHALL_1HOPCTX: Final[EvalCondition] = EvalCondition(
    "PHALL_1HOPCTX", use_placeholders=True, use_context=True, mask_neighbours=True
)


@dataclass(frozen=True)
class CandidateRegime:
    """Define a candidate regime (random and optional hard negatives)."""

    name: str
    n_random: int
    n_hard: int  # 0 for pure random


REGIME_RAND: Final[CandidateRegime] = CandidateRegime(
    "RAND", n_random=N_NEGATIVES, n_hard=0
)
REGIME_MIXED: Final[CandidateRegime] = CandidateRegime("MIXED", n_random=10, n_hard=9)

REGIME_BY_NAME: Final[dict[str, CandidateRegime]] = {
    REGIME_RAND.name: REGIME_RAND,
    REGIME_MIXED.name: REGIME_MIXED,
}


@dataclass(frozen=True)
class CandidateSetInput:
    """A pre-generated candidate set loaded from candidate JSONL."""

    qid: str
    relation: str
    relation_definition: str
    tail_type: str
    regime: CandidateRegime
    triple: Triple
    base_candidate_set: list[NodeId]
    ctx_feasible: bool
    gold_tails: list[NodeId]
    head_context_lines: list[FrozenContextEdge]
    candidate_context_lines: dict[NodeId, list[FrozenContextEdge]]


@dataclass(frozen=True)
class RenderOptions:
    """Control how nodes are rendered into prompt text."""

    use_placeholders: bool
    salt: str
    extname_attr: str | None


@dataclass(frozen=True)
class ContextLinesConfig:
    """Configure 1-hop context rendering."""

    split_value: str
    cap: int
    center_opts: RenderOptions
    other_opts: RenderOptions


@dataclass(frozen=True)
class HopSearchConfig:
    """Configure capped k-hop neighbor expansion."""

    split_value: str
    max_neighbors_per_node: int
    max_visited: int


@dataclass(frozen=True)
class PromptContextConfig:
    """Configure KG-context inclusion in prompts."""

    split_for_context: str
    head_cap: int
    candidate_cap: int


@dataclass(frozen=True)
class PromptBuilderConfig:
    """Configure prompt building."""

    salt: str
    extname_attr: str | None
    ctx: PromptContextConfig


@dataclass(frozen=True)
class PromptRequest:
    """Represent a prompt-building request."""

    head: NodeId
    rel: str
    tail_type: str
    candidates_in_label_order: list[NodeId]
    rel_definition: str
    condition: EvalCondition
    frozen_head_context: list[FrozenContextEdge] | None = None
    frozen_candidate_context: Mapping[NodeId, list[FrozenContextEdge]] | None = None


@dataclass(frozen=True)
class LLMEndpointConfig:
    """Configure an LLM endpoint."""

    model: str
    base_url: str
    api_key: str
    temperature: float
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT
    reasoning_effort: str | None = None
    max_completion_tokens: int = 65536
    system_prompt_variant: str = "strict"


@dataclass(frozen=True)
class LogprobConfig:
    """Configure logprob extraction requests."""

    top_logprobs: int
    stop: list[str]


def extract_json_object(text: str) -> JsonObject | None:
    """Extract and parse the first JSON object embedded in a string."""
    s = text.strip()
    if not s:
        return None
    i = s.find("{")
    j = s.rfind("}")
    if i == -1 or j == -1 or j <= i:
        return None
    try:
        raw = json.loads(s[i : j + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict):
        return None
    out: JsonObject = {}
    for k, v in raw.items():
        if isinstance(k, str):
            out[k] = v
    return out


def normalize_letter_item(value: object) -> str | None:
    """Normalize a value into an A-T letter if possible."""
    s = str(value).strip().upper()
    m = LETTER_RE.search(s)
    return m.group(1) if m else None


def repair_letter_ranking(ranking: object) -> tuple[list[str], bool]:
    """Repair a ranking list into a full permutation of A-T.

    Keep only valid A-T letters, de-duplicate preserving order, then
    append any missing letters at the end. Return a tuple `(ranking,
    repaired_flag)`.
    """
    repaired = False
    out: list[str] = []
    seen: set[str] = set()
    if not isinstance(ranking, list):
        ranking = []
        repaired = True
    for item in ranking:
        letter = normalize_letter_item(item)
        if letter is None:
            repaired = True
            continue
        if letter in LETTERS_20 and letter not in seen:
            out.append(letter)
            seen.add(letter)
        else:
            repaired = True
    for letter in LETTERS_20:
        if letter not in seen:
            out.append(letter)
            repaired = True
    return out, repaired


def deserialize_node_id(value: object) -> NodeId:
    """Deserialize a JSON node object back into a `NodeId`."""
    if not isinstance(value, Mapping):
        raise ValueError("Node entry must be an object.")
    node_id = value.get("node_id")
    if not isinstance(node_id, list) or len(node_id) != 2:
        raise ValueError("Node entry must contain `node_id` with exactly 2 items.")
    name, typ = node_id
    if not isinstance(name, str) or not isinstance(typ, str):
        raise ValueError("`node_id` must contain two strings.")
    return (name, typ)


def unique_triples_in_order(triples: Iterable[Triple]) -> list[Triple]:
    """Return unique triples preserving first-seen order."""
    out: list[Triple] = []
    seen: set[Triple] = set()
    for triple in triples:
        if triple in seen:
            continue
        seen.add(triple)
        out.append(triple)
    return out


def recover_base_candidate_order(
    canonical_candidates: Sequence[NodeId],
    *,
    seed: int,
    triple: Triple,
    regime_name: str,
) -> list[NodeId]:
    """Recover the pre-shuffle candidate order from the canonical export order.

    The export uses `NAME_1HOPCTX` with `shuffle=0`. Since the shuffle is deterministic,
    we can invert it as long as we know the seed and triple.
    """
    head, rel, t_gold = triple
    perm = list(range(len(canonical_candidates)))
    rng_shuf = DeterministicRng(
        seed_bytes(
            seed,
            "shuf",
            0,
            head,
            rel,
            t_gold,
            regime_name,
            COND_NAME_1HOPCTX.name,
        )
    )
    rng_shuf.shuffle(cast("MutableSequence[object]", perm))

    out: list[NodeId | None] = [None] * len(canonical_candidates)
    for shuffled_pos, original_pos in enumerate(perm):
        out[original_pos] = canonical_candidates[shuffled_pos]

    if any(x is None for x in out):
        raise RuntimeError("Failed to recover base candidate order.")

    return cast("list[NodeId]", out)


def load_base_candidate_set_from_record(
    record: Mapping[str, object],
    *,
    fallback_seed: int,
    triple: Triple,
) -> list[NodeId]:
    """Load the base candidate set from a candidate-set record.

    Preferred order:
    1. `base_candidates_unshuffled` if present
    2. reconstruct from canonical `candidates` using `source_seed`
    3. reconstruct from canonical `candidates` using CLI `fallback_seed`
    """
    raw_base = record.get("base_candidates_unshuffled")
    if isinstance(raw_base, list) and raw_base:
        out = [deserialize_node_id(x) for x in raw_base]
    else:
        raw_cands = record.get("candidates")
        regime_name = record.get("regime")
        if not isinstance(raw_cands, list):
            raise ValueError("Record is missing `candidates`.")
        if not isinstance(regime_name, str):
            raise ValueError("Record is missing `regime`.")

        canonical_candidates = [deserialize_node_id(x) for x in raw_cands]
        seed_obj = record.get("source_seed")
        source_seed = int(seed_obj) if isinstance(seed_obj, int) else fallback_seed
        out = recover_base_candidate_order(
            canonical_candidates,
            seed=source_seed,
            triple=triple,
            regime_name=regime_name,
        )

    if len(out) != N_CANDIDATES:
        raise ValueError(f"Expected {N_CANDIDATES} candidates, got {len(out)}.")
    if len(set(out)) != N_CANDIDATES:
        raise ValueError(
            f"Candidate set must contain exactly {N_CANDIDATES} unique nodes."
        )

    return out


@dataclass(frozen=True)
class FrozenContextEdge:
    """One frozen context edge, retained in structured form.

    The bundle stores both the endpoints and a `rendered` string. The string was
    written with `use_placeholders=False`, so it is only valid for conditions
    that show real names. Placeholder conditions re-render from `source`,
    `relation` and `target`, masking whichever endpoint is the block's centre --
    the same centre/other split that `get_1hop_context_lines` applies when
    context is generated live.
    """

    source: NodeId
    relation: str
    target: NodeId
    rendered: str


def _frozen_context_lines(value: object) -> list[FrozenContextEdge]:
    """Extract structured context edges from a frozen bundle block."""
    if not isinstance(value, list):
        raise ValueError("Frozen context block must be a list.")
    edges: list[FrozenContextEdge] = []
    for edge in value:
        if not isinstance(edge, dict) or not isinstance(edge.get("rendered"), str):
            raise ValueError("Frozen context edge is missing a rendered string.")
        relation = edge.get("relation")
        if not isinstance(relation, str):
            raise ValueError("Frozen context edge is missing a relation.")
        edges.append(
            FrozenContextEdge(
                source=deserialize_node_id(edge["source"]),
                relation=relation,
                target=deserialize_node_id(edge["target"]),
                rendered=edge["rendered"],
            )
        )
    return edges


def render_frozen_context(
    kg: KnowledgeGraph,
    edges: Sequence[FrozenContextEdge],
    center: NodeId,
    center_opts: RenderOptions,
    other_opts: RenderOptions,
) -> list[str]:
    """Render frozen context edges under the current condition's options.

    When the centre is shown by name the stored string is returned
    verbatim, so named conditions are byte-identical to previous runs.
    When the centre is masked the line is rebuilt from the endpoints.
    """
    if not center_opts.use_placeholders:
        return [edge.rendered for edge in edges]
    lines: list[str] = []
    for edge in edges:
        if edge.source == center:
            src_s = render_node(kg, edge.source, center_opts)
            dst_s = render_node(kg, edge.target, other_opts)
        elif edge.target == center:
            src_s = render_node(kg, edge.source, other_opts)
            dst_s = render_node(kg, edge.target, center_opts)
        else:
            # Neither endpoint is the centre. This happens only for control
            # bundles whose blocks were deliberately moved between candidates.
            # Mask nothing extra; the centre simply does not occur here.
            src_s = render_node(kg, edge.source, other_opts)
            dst_s = render_node(kg, edge.target, other_opts)
        lines.append(f"{src_s} -[{edge.relation}]-> {dst_s}")
    return lines


def _frozen_candidate_contexts(value: object) -> dict[NodeId, list[FrozenContextEdge]]:
    """Extract candidate-node keyed rendered contexts from a frozen record."""
    if not isinstance(value, list):
        raise ValueError("Frozen candidates must be a list.")
    contexts: dict[NodeId, list[FrozenContextEdge]] = {}
    for candidate in value:
        if not isinstance(candidate, dict):
            raise ValueError("Frozen candidate must be an object.")
        node = deserialize_node_id(candidate)
        contexts[node] = _frozen_context_lines(candidate.get("context_edges"))
    return contexts


def _truncate_frozen_contexts(
    contexts: Mapping[NodeId, list[FrozenContextEdge]],
    cap: int | None,
) -> dict[NodeId, list[FrozenContextEdge]]:
    """Truncate every frozen candidate context to the same prefix length."""
    return {node: lines[:cap] for node, lines in contexts.items()}


def load_candidate_jsonl_input(
    path: Path,
    *,
    fallback_seed: int,
    head_context_cap: int | None = None,
    candidate_context_cap: int | None = None,
) -> tuple[dict[str, list[CandidateSetInput]], list[str]]:
    """Load pre-generated candidate sets from JSONL.

    Only records with `record_type == "candidate_set"` are loaded.
    """
    by_rel: dict[str, list[CandidateSetInput]] = {}
    ordered_relations: list[str] = []
    seen_relations: set[str] = set()

    with path.open(encoding="utf-8") as f_in:
        for lineno, line in enumerate(f_in, start=1):
            line = line.strip()
            if not line:
                continue

            raw = json.loads(line)
            if not isinstance(raw, dict):
                continue

            record = cast("dict[str, object]", raw)
            if record.get("record_type") != "candidate_set":
                continue

            rel = record.get("relation")
            qid = record.get("qid")
            regime_name = record.get("regime")
            if (
                not isinstance(rel, str)
                or not isinstance(qid, str)
                or not isinstance(regime_name, str)
            ):
                raise ValueError(f"Invalid candidate-set record at line {lineno}.")

            head = deserialize_node_id(record.get("head"))
            gold_tail = deserialize_node_id(record.get("gold_tail"))
            triple: Triple = (head, rel, gold_tail)

            raw_gold_tails = record.get("gold_tails")
            gold_tails: list[NodeId] = [gold_tail]
            if isinstance(raw_gold_tails, list):
                for raw_g in raw_gold_tails:
                    g = deserialize_node_id(raw_g)
                    if g not in gold_tails:
                        gold_tails.append(g)

            tail_type_obj = record.get("tail_type")
            tail_type = (
                tail_type_obj
                if isinstance(tail_type_obj, str)
                else node_type(gold_tail)
            )

            rel_def_obj = record.get("relation_definition")
            rel_definition = (
                rel_def_obj
                if isinstance(rel_def_obj, str)
                else default_relation_definition(rel)
            )

            base_candidate_set = load_base_candidate_set_from_record(
                record,
                fallback_seed=fallback_seed,
                triple=triple,
            )
            if gold_tail not in base_candidate_set:
                raise ValueError(
                    f"Gold tail missing from candidate set at line {lineno}."
                )
            gold_tails = [g for g in gold_tails if g in base_candidate_set]

            regime = REGIME_BY_NAME.get(
                regime_name, CandidateRegime(regime_name, n_random=0, n_hard=0)
            )

            item = CandidateSetInput(
                qid=qid,
                relation=rel,
                relation_definition=rel_definition,
                tail_type=tail_type,
                regime=regime,
                triple=triple,
                base_candidate_set=base_candidate_set,
                ctx_feasible=bool(record.get("original_ctx_feasible")),
                gold_tails=gold_tails,
                head_context_lines=_frozen_context_lines(
                    record.get("head_context_edges")
                )[:head_context_cap],
                candidate_context_lines=_truncate_frozen_contexts(
                    _frozen_candidate_contexts(record.get("candidates")),
                    candidate_context_cap,
                ),
            )

            by_rel.setdefault(rel, []).append(item)
            if rel not in seen_relations:
                seen_relations.add(rel)
                ordered_relations.append(rel)

    return by_rel, ordered_relations


def sha256_hex(text: str) -> str:
    """Return the SHA-256 hex digest for a string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def node_name(node: NodeId) -> str:
    """Return the KG node's name component."""
    return str(node[0])


def node_type(node: NodeId) -> str:
    """Return the KG node's type component."""
    return str(node[1])


def get_node_extname(kg: KnowledgeGraph, node: NodeId, extname_attr: str) -> str | None:
    """Return the external name attribute for a node, if present."""
    attrs = cast("Mapping[str, object]", kg.nodes[node])
    v = attrs.get(extname_attr)
    return None if v is None else str(v)


def make_placeholder(node_id: NodeId, salt: str) -> str:
    """Create a deterministic placeholder ID for a node."""
    return "E_" + sha256_hex(f"{salt}|{node_id!s}")[:8]


def render_node(kg: KnowledgeGraph, node: NodeId, opts: RenderOptions) -> str:
    """Render a node into prompt text according to render options."""
    t = node_type(node)
    if opts.use_placeholders:
        ph = make_placeholder(node, opts.salt)
        return f"{ph} ({t})"
    nm = node_name(node)
    ext = get_node_extname(kg, node, opts.extname_attr) if opts.extname_attr else None
    if ext and ext != nm:
        return f"{nm} / {ext} ({t})"
    return f"{nm} ({t})"


def serialize_node(
    kg: KnowledgeGraph, node: NodeId, extname_attr: str | None
) -> dict[str, object]:
    """Serialize a node into a JSON-friendly object."""
    out: dict[str, object] = {
        "node_id": [node_name(node), node_type(node)],
        "name": node_name(node),
        "type": node_type(node),
    }
    ext = get_node_extname(kg, node, extname_attr) if extname_attr else None
    if ext is not None:
        out["ext_name"] = ext
    return out


def serialize_context_edge(
    kg: KnowledgeGraph,
    *,
    center: NodeId,
    src: NodeId,
    rel: str,
    dst: NodeId,
    extname_attr: str | None,
) -> dict[str, object]:
    """Serialize one incident context edge in a JSON-friendly form."""
    name_opts = RenderOptions(
        use_placeholders=False,
        salt="",
        extname_attr=extname_attr,
    )
    return {
        "source": serialize_node(kg, src, extname_attr),
        "relation": rel,
        "target": serialize_node(kg, dst, extname_attr),
        "center_role": "source" if src == center else "target",
        "rendered": (
            f"{render_node(kg, src, name_opts)} -[{rel}]-> "
            f"{render_node(kg, dst, name_opts)}"
        ),
    }


def get_1hop_context_edge_records(
    kg: KnowledgeGraph,
    center: NodeId,
    cfg: ContextLinesConfig,
    extname_attr: str | None,
) -> list[dict[str, object]]:
    """Return structured 1-hop context edges around a center node."""
    out: list[dict[str, object]] = []
    for src, rel, dst in iter_incident_edges_capped(kg, center, cfg):
        out.append(
            serialize_context_edge(
                kg,
                center=center,
                src=src,
                rel=rel,
                dst=dst,
                extname_attr=extname_attr,
            )
        )
    return out


def iter_incident_edges_capped(
    kg: KnowledgeGraph,
    center: NodeId,
    cfg: ContextLinesConfig,
) -> Iterable[tuple[NodeId, str, NodeId]]:
    """Iterate unique incident edges up to a cap.

    The iteration order is outgoing edges first, then incoming edges.
    Edges are deduplicated on `(src, rel, dst)`.
    """
    if cfg.cap <= 0:
        return
    seen: set[tuple[NodeId, str, NodeId]] = set()
    yielded = 0
    for u, v, _k, data in kg.out_edges(center, keys=True, data=True):
        data_map = cast("Mapping[str, object]", data)
        if data_map.get("split") != cfg.split_value:
            continue
        rel = data_map.get("type")
        if not isinstance(rel, str):
            continue
        sig = (cast("NodeId", u), rel, cast("NodeId", v))
        if sig in seen:
            continue
        seen.add(sig)
        yield sig
        yielded += 1
        if yielded >= cfg.cap:
            return
    for u, v, _k, data in kg.in_edges(center, keys=True, data=True):
        data_map = cast("Mapping[str, object]", data)
        if data_map.get("split") != cfg.split_value:
            continue
        rel = data_map.get("type")
        if not isinstance(rel, str):
            continue
        sig = (cast("NodeId", u), rel, cast("NodeId", v))
        if sig in seen:
            continue
        seen.add(sig)
        yield sig
        yielded += 1
        if yielded >= cfg.cap:
            return


def get_1hop_context_lines(
    kg: KnowledgeGraph,
    center: NodeId,
    cfg: ContextLinesConfig,
) -> list[str]:
    """Build 1-hop context lines around a center node using a capped edge
    iterator."""
    lines: list[str] = []
    for src, rel, dst in iter_incident_edges_capped(kg, center, cfg):
        if src == center:
            src_s = render_node(kg, src, cfg.center_opts)
            dst_s = render_node(kg, dst, cfg.other_opts)
        else:
            src_s = render_node(kg, src, cfg.other_opts)
            dst_s = render_node(kg, dst, cfg.center_opts)
        lines.append(f"{src_s} -[{rel}]-> {dst_s}")
    return lines


def compute_split_degree(
    kg: KnowledgeGraph, split_value: str | None
) -> dict[NodeId, int]:
    """Compute per-node degree restricted to a split (or all edges if split is
    None)."""
    deg: dict[NodeId, int] = {cast("NodeId", n): 0 for n in kg.nodes}
    for u, v, _k, data in kg.edges(keys=True, data=True):
        data_map = cast("Mapping[str, object]", data)
        if split_value is None or data_map.get("split") == split_value:
            deg[cast("NodeId", u)] += 1
            deg[cast("NodeId", v)] += 1
    return deg


def neighbors_any_direction_capped(
    kg: KnowledgeGraph,
    node: NodeId,
    split_value: str,
    cap: int,
) -> set[NodeId]:
    """Return up to `cap` neighbors of `node` from a split, in any
    direction."""
    nb: set[NodeId] = set()
    if cap <= 0:
        return nb
    for _u, v, _k, data in kg.out_edges(node, keys=True, data=True):
        data_map = cast("Mapping[str, object]", data)
        if data_map.get("split") != split_value:
            continue
        nb.add(cast("NodeId", v))
        if len(nb) >= cap:
            return nb
    for u, _v, _k, data in kg.in_edges(node, keys=True, data=True):
        data_map = cast("Mapping[str, object]", data)
        if data_map.get("split") != split_value:
            continue
        nb.add(cast("NodeId", u))
        if len(nb) >= cap:
            return nb
    return nb


def nodes_within_k_hops_capped(
    kg: KnowledgeGraph,
    start: NodeId,
    k: int,
    cfg: HopSearchConfig,
) -> set[NodeId]:
    """Return an approximate set of nodes within `k` hops using caps to prevent
    blowups."""
    visited: set[NodeId] = {start}
    frontier: set[NodeId] = {start}
    for _depth in range(k):
        nxt: set[NodeId] = set()
        for x in frontier:
            for y in neighbors_any_direction_capped(
                kg, x, split_value=cfg.split_value, cap=cfg.max_neighbors_per_node
            ):
                if y in visited:
                    continue
                visited.add(y)
                nxt.add(y)
                if len(visited) >= cfg.max_visited:
                    visited.discard(start)
                    return visited
        frontier = nxt
        if not frontier:
            break
    visited.discard(start)
    return visited


def load_relation_definitions(path: Path | None) -> dict[str, str]:
    """Load relation definitions from a JSON file."""
    if path is None:
        return {}
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


def load_exclude_relations(path: Path | None) -> set[str]:
    """Load a JSON list of relation names to exclude."""
    if path is None:
        return set()
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        return set()
    out: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            out.add(item)
    return out


def select_top_relations(
    kg: KnowledgeGraph,
    n_relations: int,
    exclude_relations: set[str],
) -> list[str]:
    """Select the most frequent relations in the test split (excluding
    some)."""
    counts: dict[str, int] = {}
    for _u, _v, _k, data in kg.edges(keys=True, data=True):
        data_map = cast("Mapping[str, object]", data)
        if data_map.get("split") != "test":
            continue
        rel = data_map.get("type")
        if not isinstance(rel, str):
            continue
        if rel in exclude_relations:
            continue
        counts[rel] = counts.get(rel, 0) + 1
    top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:n_relations]
    return [r for r, _c in top]


def collect_test_triples(
    kg: KnowledgeGraph,
    relations: Sequence[str],
) -> dict[str, list[Triple]]:
    """Collect unique test triples grouped by relation."""
    by_rel: dict[str, list[Triple]] = {r: [] for r in relations}
    seen: set[Triple] = set()
    for u, v, _k, data in kg.edges(keys=True, data=True):
        data_map = cast("Mapping[str, object]", data)
        if data_map.get("split") != "test":
            continue
        rel = data_map.get("type")
        if not isinstance(rel, str):
            continue
        if rel not in by_rel:
            continue
        triple: Triple = (cast("NodeId", u), rel, cast("NodeId", v))
        if triple in seen:
            continue
        seen.add(triple)
        by_rel[rel].append(triple)
    return by_rel


def build_nodes_by_type(kg: KnowledgeGraph) -> dict[str, list[NodeId]]:
    """Index nodes by their type."""
    out: dict[str, list[NodeId]] = {}
    for n in kg.nodes:
        node = cast("NodeId", n)
        out.setdefault(node_type(node), []).append(node)
    return out


class PositiveTailCache:
    """Cache all known positive tails for `(head, relation)` across all
    splits."""

    def __init__(self, kg: KnowledgeGraph) -> None:
        """Initialize the cache for a KG."""
        self.kg = kg
        self._cache: dict[tuple[NodeId, str], set[NodeId]] = {}

    def get_pos_tails(self, head: NodeId, rel: str) -> set[NodeId]:
        """Return all known positive tails for `(head, rel)`."""
        key = (head, rel)
        if key in self._cache:
            return self._cache[key]
        tails: set[NodeId] = set()
        for _u, v, _k, data in self.kg.out_edges(head, keys=True, data=True):
            data_map = cast("Mapping[str, object]", data)
            if data_map.get("type") != rel:
                continue
            tail = cast("NodeId", v)
            if int(self.kg.degree[tail]) > 1:
                tails.add(tail)
        self._cache[key] = tails
        return tails


@dataclass(frozen=True)
class CandidateSamplerConfig:
    """Configure candidate sampling."""

    ctx_degree: dict[NodeId, int]
    hop_search: HopSearchConfig
    split_for_hardness: str


class CandidateSampler:
    """Sample 20-way candidate sets for tail prediction."""

    def __init__(
        self,
        kg: KnowledgeGraph,
        nodes_by_type: dict[str, list[NodeId]],
        pos_cache: PositiveTailCache,
        cfg: CandidateSamplerConfig,
    ) -> None:
        """Initialize the sampler."""
        self.kg = kg
        self.nodes_by_type = nodes_by_type
        self.pos_cache = pos_cache
        self.cfg = cfg

    def sample(
        self,
        triple: Triple,
        regime: CandidateRegime,
        rng: DeterministicRng,
        extra_golds: Sequence[NodeId] | None = None,
    ) -> list[NodeId]:
        """Sample a candidate set for a triple under a regime.

        `extra_golds` adds further gold tails (multi-gold). The total candidate
        count stays fixed at `N_CANDIDATES`; negatives shrink accordingly.
        """
        head, rel, t_gold = triple
        golds: list[NodeId] = [t_gold]
        for g in extra_golds or []:
            if g not in golds and len(golds) < N_CANDIDATES - 1:
                golds.append(g)
        n_gold = len(golds)
        n_negatives = N_CANDIDATES - n_gold
        tail_t = node_type(t_gold)
        pool_all = [
            x for x in self.nodes_by_type[tail_t] if self.cfg.ctx_degree.get(x, 0) > 0
        ]
        pos_tails = set(self.pos_cache.get_pos_tails(head, rel))
        pos_tails.update(golds)
        pool = [x for x in pool_all if x not in pos_tails]
        if len(pool) < n_negatives:
            raise InsufficientNegativePoolError(
                required=n_negatives, available=len(pool)
            )
        negatives: list[NodeId] = []
        if regime.n_hard > 0:
            hard2 = nodes_within_k_hops_capped(self.kg, head, 2, self.cfg.hop_search)
            hard3 = nodes_within_k_hops_capped(self.kg, head, 3, self.cfg.hop_search)
            hard_set = hard2 if len(hard2) >= regime.n_hard else hard3
            hard_list = [
                x
                for x in hard_set
                if node_type(x) == tail_t
                and x not in pos_tails
                and self.cfg.ctx_degree.get(x, 0) > 0
            ]
            hard_list = list(set(hard_list))
            rng.shuffle(cast("MutableSequence[object]", hard_list))
            take_hard = hard_list[: min(regime.n_hard, n_negatives)]
            negatives.extend(take_hard)
            n_needed_random = n_negatives - len(negatives)
            pool_rem = [x for x in pool if x not in set(negatives)]
            sampled = rng.sample(cast("Sequence[object]", pool_rem), n_needed_random)
            negatives.extend(cast("list[NodeId]", sampled))
        else:
            sampled = rng.sample(cast("Sequence[object]", pool), n_negatives)
            negatives = cast("list[NodeId]", sampled)
        candidates = [*golds, *negatives]
        if len(set(candidates)) != N_CANDIDATES:
            candidates = self._dedupe_and_fill(golds, negatives, pool, rng)
        return candidates

    def _dedupe_and_fill(
        self,
        golds: Sequence[NodeId],
        negatives: list[NodeId],
        pool: list[NodeId],
        rng: DeterministicRng,
    ) -> list[NodeId]:
        """Ensure the candidate list has exactly 20 unique nodes."""
        uniq: list[NodeId] = list(dict.fromkeys(golds))
        used: set[NodeId] = set(uniq)
        for x in negatives:
            if x in used:
                continue
            if len(uniq) >= N_CANDIDATES:
                break
            uniq.append(x)
            used.add(x)
        pool_extra = [x for x in pool if x not in used]
        while len(uniq) < N_CANDIDATES:
            pick = cast("NodeId", rng.choice(cast("Sequence[object]", pool_extra)))
            uniq.append(pick)
            used.add(pick)
            pool_extra = [x for x in pool_extra if x not in used]
        return uniq


class PromptBuilder:
    """Build user prompts for classifier (logprobs) and listwise JSON ranking
    modes."""

    def __init__(self, kg: KnowledgeGraph, cfg: PromptBuilderConfig) -> None:
        """Initialize the prompt builder."""
        self.kg = kg
        self.cfg = cfg

    def build_classifier_prompt(self, req: PromptRequest) -> str:
        """Build a single-letter classifier prompt for A-T candidates."""
        head_opts = RenderOptions(
            use_placeholders=req.condition.use_placeholders,
            salt=self.cfg.salt,
            extname_attr=self.cfg.extname_attr,
        )
        other_opts = RenderOptions(
            use_placeholders=req.condition.mask_neighbours,
            salt=self.cfg.salt,
            extname_attr=self.cfg.extname_attr,
        )
        head_s = render_node(self.kg, req.head, head_opts)
        lines: list[str] = [
            "TASK",
            "Complete the KG triple (HEAD, RELATION, ?). Choose the best candidate tail entity.",
            "",
            "RELATION",
            f"Name: {req.rel}",
            f"Definition: {req.rel_definition}",
            f"Tail entity type: {req.tail_type}",
            "",
            "HEAD",
            head_s,
            "",
        ]
        if req.condition.use_context:
            head_ctx = (
                render_frozen_context(
                    self.kg,
                    req.frozen_head_context,
                    req.head,
                    head_opts,
                    other_opts,
                )
                if req.frozen_head_context is not None
                else get_1hop_context_lines(
                    self.kg,
                    req.head,
                    ContextLinesConfig(
                        split_value=self.cfg.ctx.split_for_context,
                        cap=self.cfg.ctx.head_cap,
                        center_opts=head_opts,
                        other_opts=other_opts,
                    ),
                )
            )
            lines.append("HEAD 1-HOP KG CONTEXT (allowed facts only; up to 30 edges)")
            lines.extend(head_ctx or ["(none)"])
            lines.append("")
        lines.append("CANDIDATE TAIL ENTITIES (exactly one is correct)")
        for i, cand in enumerate(req.candidates_in_label_order):
            letter = LETTERS_20[i]
            cand_s = render_node(self.kg, cand, head_opts)
            lines.append(f"{letter}) {cand_s}")
            if req.condition.use_context:
                cand_ctx = (
                    render_frozen_context(
                        self.kg,
                        req.frozen_candidate_context[cand],
                        cand,
                        head_opts,
                        other_opts,
                    )
                    if req.frozen_candidate_context is not None
                    else get_1hop_context_lines(
                        self.kg,
                        cand,
                        ContextLinesConfig(
                            split_value=self.cfg.ctx.split_for_context,
                            cap=self.cfg.ctx.candidate_cap,
                            center_opts=head_opts,
                            other_opts=other_opts,
                        ),
                    )
                )
                lines.append(
                    f"{letter} 1-HOP KG CONTEXT (allowed facts only; up to 5 edges)"
                )
                lines.extend(cand_ctx or ["(none)"])
            lines.append("")
        lines.append("Valid outputs: " + " ".join(LETTERS_20))
        lines.append("ANSWER (line 1 only, one letter A-T):")
        return "\n".join(lines)

    def build_listwise_prompt(self, req: PromptRequest) -> str:
        """Build a listwise JSON reranking prompt for A-T candidates."""
        head_opts = RenderOptions(
            use_placeholders=req.condition.use_placeholders,
            salt=self.cfg.salt,
            extname_attr=self.cfg.extname_attr,
        )
        other_opts = RenderOptions(
            use_placeholders=req.condition.mask_neighbours,
            salt=self.cfg.salt,
            extname_attr=self.cfg.extname_attr,
        )
        head_s = render_node(self.kg, req.head, head_opts)
        lines: list[str] = [
            "QUERY",
            "Complete (HEAD, RELATION, ?). Return a full ranking of the candidate letters A..T.",
            "",
            "RELATION",
            f"Name: {req.rel}",
            f"Definition: {req.rel_definition}",
            f"Tail entity type: {req.tail_type}",
            "",
            "HEAD",
            head_s,
            "",
        ]
        if req.condition.use_context:
            head_ctx = (
                render_frozen_context(
                    self.kg,
                    req.frozen_head_context,
                    req.head,
                    head_opts,
                    other_opts,
                )
                if req.frozen_head_context is not None
                else get_1hop_context_lines(
                    self.kg,
                    req.head,
                    ContextLinesConfig(
                        split_value=self.cfg.ctx.split_for_context,
                        cap=self.cfg.ctx.head_cap,
                        center_opts=head_opts,
                        other_opts=other_opts,
                    ),
                )
            )
            lines.append("HEAD 1-HOP KG CONTEXT (allowed facts only; up to 30 edges)")
            lines.extend(head_ctx or ["(none)"])
            lines.append("")
        lines.append("CANDIDATES (tail entities)")
        for i, cand in enumerate(req.candidates_in_label_order):
            letter = LETTERS_20[i]
            cand_s = render_node(self.kg, cand, head_opts)
            lines.append(f"{letter}) {cand_s}")
            if req.condition.use_context:
                cand_ctx = (
                    render_frozen_context(
                        self.kg,
                        req.frozen_candidate_context[cand],
                        cand,
                        head_opts,
                        other_opts,
                    )
                    if req.frozen_candidate_context is not None
                    else get_1hop_context_lines(
                        self.kg,
                        cand,
                        ContextLinesConfig(
                            split_value=self.cfg.ctx.split_for_context,
                            cap=self.cfg.ctx.candidate_cap,
                            center_opts=head_opts,
                            other_opts=other_opts,
                        ),
                    )
                )
                lines.append(
                    f"{letter} 1-HOP KG CONTEXT (allowed facts only; up to 5 edges)"
                )
                lines.extend(cand_ctx or ["(none)"])
            lines.append("")
        lines.append(
            'Return JSON only: {"ranking":[...],"choice":"A","confidence":0.0}'
        )
        return "\n".join(lines)


def _to_str_object_dict(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping):
        return {}
    return {k: v for k, v in value.items() if isinstance(k, str)}


def _is_nonstring_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


def extract_top_logprobs_from_response(ai_message: AIMessage) -> list[LogprobEntry]:
    """Extract top-logprobs for the first generated token from an AIMessage."""
    meta = _to_str_object_dict(getattr(ai_message, "response_metadata", {}) or {})
    addl = _to_str_object_dict(getattr(ai_message, "additional_kwargs", {}) or {})
    top = _extract_top_logprobs_from_container(meta.get("logprobs"))
    if top:
        return top
    return _extract_top_logprobs_from_container(addl.get("logprobs"))


def _extract_top_logprobs_from_container(container: object) -> list[LogprobEntry]:
    if not isinstance(container, Mapping):
        return []
    content = container.get("content")
    if _is_nonstring_sequence(content) and content:
        first = content[0]
        if isinstance(first, Mapping):
            top = first.get("top_logprobs")
            if _is_nonstring_sequence(top):
                return [_to_str_object_dict(x) for x in top if isinstance(x, Mapping)]
    top2 = container.get("top_logprobs")
    if _is_nonstring_sequence(top2) and top2 and _is_nonstring_sequence(top2[0]):
        first_list = top2[0]
        return [_to_str_object_dict(x) for x in first_list if isinstance(x, Mapping)]
    return []


def normalize_letter_token(token: str) -> str | None:
    """Normalize a token to a single A-T letter, if possible."""
    t = token.strip()
    return t if len(t) == 1 and t in LETTERS_20 else None


def _is_retryable_api_error(err: openai.APIError) -> bool:
    """Return True if the error is a transient one worth retrying."""
    if isinstance(err, (openai.APITimeoutError, openai.APIConnectionError)):
        return True
    if isinstance(err, openai.APIStatusError):
        return err.status_code in RETRYABLE_STATUS_CODES
    return False


class ListwiseLetterReranker:
    """Call an LLM to produce a listwise JSON ranking over A-T candidates."""

    def __init__(self, endpoint: LLMEndpointConfig) -> None:
        """Initialize the listwise reranker."""
        self.llm = ChatOpenAI(
            model=endpoint.model,
            base_url=endpoint.base_url,
            api_key=endpoint.api_key,
            temperature=endpoint.temperature,
            timeout=endpoint.request_timeout,
            max_retries=0,
            max_completion_tokens=endpoint.max_completion_tokens,
        )
        self.system_prompt_variant = endpoint.system_prompt_variant
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", listwise_system_prompt(endpoint.system_prompt_variant)),
                ("user", "{text}"),
            ]
        )
        llm_bound = (
            self.llm.bind(extra_body={"reasoning_effort": endpoint.reasoning_effort})
            if endpoint.reasoning_effort is not None
            else self.llm
        )
        self.chain = self.prompt | llm_bound

    def rerank(
        self, user_prompt: str
    ) -> tuple[JsonObject | None, str, dict[str, object]]:
        """Return `(parsed_json, response_str, metadata)` from a listwise call."""
        for attempt in range(MAX_RETRIES + 1):
            try:
                ai_message = cast("AIMessage", self.chain.invoke({"text": user_prompt}))
                txt = (getattr(ai_message, "content", "") or "").strip()
                meta = _to_str_object_dict(
                    getattr(ai_message, "response_metadata", {}) or {}
                )
                return extract_json_object(txt), txt, meta
            except openai.APIError as err:
                if not _is_retryable_api_error(err) or attempt >= MAX_RETRIES:
                    raise
                wait = RETRY_BASE_WAIT * (2.0**attempt)
                status = getattr(err, "status_code", "?")
                print(
                    f"[retry {attempt + 1}/{MAX_RETRIES}] "
                    f"{type(err).__name__} (HTTP {status}) — waiting {wait:.0f}s"
                )
                time.sleep(wait)
        raise RuntimeError("retry loop exhausted")  # unreachable


class LangChainLLMScorer:
    """Call an LLM and extract first-token top-logprobs for A-T letters."""

    def __init__(self, endpoint: LLMEndpointConfig, lp_cfg: LogprobConfig) -> None:
        """Initialize the scorer with endpoint and logprob settings."""
        self.llm = ChatOpenAI(
            model=endpoint.model,
            base_url=endpoint.base_url,
            api_key=endpoint.api_key,
            temperature=endpoint.temperature,
            timeout=endpoint.request_timeout,
            max_retries=0,
            max_completion_tokens=endpoint.max_completion_tokens,
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("user", "{text}"),
            ]
        )
        bind_kwargs: dict[str, object] = {
            "logprobs": True,
            "top_logprobs": lp_cfg.top_logprobs,
            "stop": lp_cfg.stop,
        }
        if endpoint.reasoning_effort is not None:
            bind_kwargs["extra_body"] = {"reasoning_effort": endpoint.reasoning_effort}
        self.llm_with_lp = self.llm.bind(**bind_kwargs)
        self.chain = self.prompt | self.llm_with_lp

    def score_letters(
        self, user_prompt: str
    ) -> tuple[str, dict[str, float], dict[str, object]]:
        """Score A-T letters via first-token logprobs.

        Return a tuple `(output_text, letter_logprobs, usage_metadata)`.
        """
        ai_message: AIMessage | None = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                ai_message = cast("AIMessage", self.chain.invoke({"text": user_prompt}))
                break
            except openai.APIError as err:
                if not _is_retryable_api_error(err) or attempt >= MAX_RETRIES:
                    raise
                wait = RETRY_BASE_WAIT * (2.0**attempt)
                status = getattr(err, "status_code", "?")
                print(
                    f"[retry {attempt + 1}/{MAX_RETRIES}] "
                    f"{type(err).__name__} (HTTP {status}) — waiting {wait:.0f}s"
                )
                time.sleep(wait)
        if ai_message is None:
            raise RuntimeError("retry loop exhausted")  # unreachable
        out_text = (getattr(ai_message, "content", "") or "").strip()
        top = extract_top_logprobs_from_response(ai_message)
        letter_lp: dict[str, float] = {}
        for item in top:
            tok_obj = item.get("token")
            lp_obj = item.get("logprob")
            if not isinstance(tok_obj, str):
                continue
            if not isinstance(lp_obj, (float, int)):
                continue
            letter = normalize_letter_token(tok_obj)
            if letter is None:
                continue
            lp = float(lp_obj)
            if (letter not in letter_lp) or (lp > letter_lp[letter]):
                letter_lp[letter] = lp
        meta = _to_str_object_dict(getattr(ai_message, "response_metadata", {}) or {})
        usage_obj = meta.get("usage")
        usage = (
            _to_str_object_dict(usage_obj) if isinstance(usage_obj, Mapping) else meta
        )
        return out_text, letter_lp, usage


def compute_rank(letter_scores: dict[str, float], gold_letter: str) -> int:
    """Compute the 1-based rank of `gold_letter` under descending
    `letter_scores`."""
    ordered = sorted(letter_scores.items(), key=lambda kv: kv[1], reverse=True)
    for i, (letter, _score) in enumerate(ordered, start=1):
        if gold_letter == letter:
            return i
    return len(letter_scores) + 1


def compute_filtered_ranks(
    letter_scores: Mapping[str, float],
    gold_letters: Sequence[str],
) -> dict[str, int]:
    """Return the filtered 1-based rank of each gold letter.

    A gold's filtered rank excludes the *other* gold letters from the
    comparison set, matching the standard KG filtered-ranking convention
    (cf. ULTRA `tasks.compute_ranking` with `strict_negative_mask`).
    """
    gold_set = set(gold_letters)
    ranks: dict[str, int] = {}
    for gold in gold_letters:
        gold_score = letter_scores.get(gold, DEFAULT_FLOOR_LOGPROB)
        ahead = sum(
            1
            for letter, score in letter_scores.items()
            if letter not in gold_set and score >= gold_score
        )
        ranks[gold] = ahead + 1
    return ranks


def summarize_gold_metrics(
    filtered_ranks: Mapping[str, int],
    primary_letter: str,
) -> dict[str, object]:
    """Summarize per-gold filtered ranks into primary/best/macro metrics.

    The `gold_rank`/`rr`/`hits@k` keys describe the primary gold (the test
    triple's tail) and reduce to the legacy single-gold behaviour when there
    is exactly one gold. `*_best` keys take the best (smallest) rank across
    golds; `*_macro` keys average over golds.
    """
    ranks = list(filtered_ranks.values()) or [N_CANDIDATES]
    n = len(ranks)
    best = min(ranks)
    primary = filtered_ranks.get(primary_letter, best)
    out: dict[str, object] = {
        "n_gold": n,
        "gold_letters": list(filtered_ranks.keys()),
        "gold_ranks": dict(filtered_ranks),
        "gold_rank": primary,
        "rr": 1.0 / primary,
        "gold_rank_best": best,
        "rr_best": 1.0 / best,
        "rr_macro": sum(1.0 / r for r in ranks) / n,
    }
    for k in HITS_AT_VALUES:
        out[f"hits@{k}"] = int(primary <= k)
        out[f"hits_best@{k}"] = int(best <= k)
        out[f"hits_macro@{k}"] = sum(int(r <= k) for r in ranks) / n
    return out


def resolve_api_key(cli_key: str | None) -> str:
    """Resolve an API key from CLI or environment variables."""
    if cli_key:
        return cli_key
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise MissingApiKeyError
    return api_key


@dataclass(frozen=True)
class CLIArgs:
    """Typed CLI arguments."""

    kg_path: Path
    out_dir: Path
    model: str
    base_url: str
    api_key: str | None
    scoring_mode: ScoringMode
    exclude_relations_json: Path | None
    relation_definitions_json: Path | None
    n_relations: int
    n_per_relation: int
    seed: int
    placeholder_salt: str
    extname_attr: str | None
    kh: int
    kc: int
    n_shuffles: int
    temperature: float
    do_mixed: bool
    verbose: bool
    max_neighbors_per_node: int
    max_visited: int
    dry_run: bool
    candidate_jsonl_in: Path | None
    reasoning_effort: str | None
    max_completion_tokens: int
    include_empty_context: bool
    max_gold: int
    gold_split: str
    request_timeout: float
    resume: bool
    conditions: str | None = None
    system_prompt_variant: str = "strict"
    shuffle_seed_condition: str | None = None


def parse_args() -> CLIArgs:
    """Parse command-line arguments."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg-path", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--model", default="gemini_3_1_pro")
    ap.add_argument(
        "--conditions",
        default=None,
        help=(
            "Comma-separated subset of NAME_NOCTX,NAME_1HOPCTX,PH_1HOPCTX,PH_NOCTX,"
            "PHALL_1HOPCTX to evaluate. Default evaluates the four primary conditions; "
            "PHALL_1HOPCTX (every context entity masked) must be requested explicitly. "
            "Use this to re-run a single condition into a fresh --out-dir without "
            "repeating the others; --resume keys on (relation, regime, qid) and cannot "
            "do this."
        ),
    )
    ap.add_argument(
        "--system-prompt-variant",
        default="strict",
        choices=sorted(SYSTEM_PROMPT_VARIANTS),
        help=(
            "Listwise system-prompt instruction variant. 'strict' is the historical "
            "prompt (forbids outside knowledge); 'neutral' drops those two sentences; "
            "'permissive' explicitly allows outside knowledge. Recorded per result row."
        ),
    )
    ap.add_argument(
        "--shuffle-seed-condition",
        default=None,
        help=(
            "Borrow another condition's candidate orders: the shuffle seed uses this "
            "condition name instead of the evaluated condition's own name, so paired "
            "contrasts compare identical list positions (e.g. PHALL_1HOPCTX with "
            "PH_1HOPCTX). Default keeps each condition's own draw. Recorded per row."
        ),
    )
    ap.add_argument("--endpoint-url", default=os.getenv("LLM_ENDPOINT_URL"), help="OpenAI-compatible endpoint URL (or set LLM_ENDPOINT_URL; required for live calls).")
    ap.add_argument("--api-key", default=None)
    ap.add_argument(
        "--scoring-mode", choices=["logprobs", "listwise"], default="logprobs"
    )
    ap.add_argument("--exclude-relations-json", default=None, type=Path)
    ap.add_argument("--relation-definitions-json", default=None, type=Path)
    ap.add_argument("--n-relations", type=int, default=5)
    ap.add_argument("--n-per-relation", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--placeholder-salt", default="bench_salt_v1")
    ap.add_argument("--extname-attr", default=None)
    ap.add_argument("--kh", type=int, default=30)
    ap.add_argument("--kc", type=int, default=5)
    ap.add_argument("--n-shuffles", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--do-mixed", action="store_true")
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--max-neighbors-per-node", type=int, default=500)
    ap.add_argument("--max-visited", type=int, default=20000)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Only generate candidate-export JSONL and skip LLM inference.",
    )
    ap.add_argument(
        "--candidate-jsonl-in",
        default=None,
        type=Path,
        help=(
            "Use a pre-generated candidate JSONL as input instead of sampling "
            "candidate sets from the KG. The KG is still loaded for prompt/context rendering."
        ),
    )
    ap.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["low", "medium", "high"],
        help=(
            "Set the model's reasoning effort via extra_body (low/medium/high). "
            "Use 'low' to minimise reasoning tokens and speed up thinking models "
            "like Gemini 3 Flash. Leave unset to use the model default."
        ),
    )
    ap.add_argument(
        "--max-completion-tokens",
        type=int,
        default=65536,
        help="Maximum completion allowance, including provider reasoning tokens.",
    )
    ap.add_argument(
        "--include-empty-context",
        action="store_true",
        help="Evaluate context conditions with explicit empty-context sentinels.",
    )
    ap.add_argument(
        "--max-gold",
        type=int,
        default=1,
        help=(
            "Maximum number of gold tails per candidate set (default 1). When >1 "
            "and sampling candidates from the KG, extra gold tails are drawn from "
            "other positive edges of the same (head, relation) on --gold-split. "
            "Ignored for sets loaded via --candidate-jsonl-in (their gold sets are "
            "taken from the JSONL)."
        ),
    )
    ap.add_argument(
        "--gold-split",
        default="test",
        help="Edge split used to source additional gold tails when --max-gold > 1.",
    )
    ap.add_argument(
        "--request-timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
        help=(
            "Per-request wall-clock timeout in seconds for a single LLM call "
            f"(default {DEFAULT_REQUEST_TIMEOUT:.0f}). Guards against hung "
            "connections that would otherwise freeze the run indefinitely."
        ),
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume a previously interrupted run: skip already-completed "
            "(relation, regime, qid) keys found in the existing output JSONL and "
            "append new results instead of overwriting. The last (possibly "
            "partial) key is re-evaluated to avoid duplicate or missing rows."
        ),
    )
    ns = ap.parse_args()
    return CLIArgs(
        kg_path=ns.kg_path,
        out_dir=ns.out_dir,
        model=str(ns.model),
        base_url=str(ns.endpoint_url) if ns.endpoint_url else '',
        api_key=cast("str | None", ns.api_key),
        scoring_mode=cast("ScoringMode", ns.scoring_mode),
        exclude_relations_json=cast("Path | None", ns.exclude_relations_json),
        relation_definitions_json=cast("Path | None", ns.relation_definitions_json),
        n_relations=int(ns.n_relations),
        n_per_relation=int(ns.n_per_relation),
        seed=int(ns.seed),
        placeholder_salt=str(ns.placeholder_salt),
        extname_attr=cast("str | None", ns.extname_attr),
        kh=int(ns.kh),
        kc=int(ns.kc),
        n_shuffles=int(ns.n_shuffles),
        temperature=float(ns.temperature),
        do_mixed=bool(ns.do_mixed),
        verbose=bool(ns.verbose),
        max_neighbors_per_node=int(ns.max_neighbors_per_node),
        max_visited=int(ns.max_visited),
        dry_run=bool(ns.dry_run),
        candidate_jsonl_in=cast("Path | None", ns.candidate_jsonl_in),
        reasoning_effort=cast("str | None", ns.reasoning_effort),
        max_completion_tokens=int(ns.max_completion_tokens),
        include_empty_context=bool(ns.include_empty_context),
        max_gold=int(ns.max_gold),
        gold_split=str(ns.gold_split),
        request_timeout=float(ns.request_timeout),
        resume=bool(ns.resume),
        conditions=cast("str | None", ns.conditions),
        system_prompt_variant=str(ns.system_prompt_variant),
        shuffle_seed_condition=cast("str | None", ns.shuffle_seed_condition),
    )


@dataclass(frozen=True)
class OutputPaths:
    """Output file paths for a run."""

    jsonl_path: Path
    summary_csv_path: Path
    ctx_csv_path: Path
    candidate_jsonl_path: Path


def prepare_output_paths(out_dir: Path) -> OutputPaths:
    """Create output directory and return output file paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return OutputPaths(
        jsonl_path=out_dir / "llm_trackb_results.jsonl",
        summary_csv_path=out_dir / "llm_trackb_summary.csv",
        ctx_csv_path=out_dir / "ctx_feasibility.csv",
        candidate_jsonl_path=out_dir / "llm_trackb_candidates.jsonl",
    )


def default_relation_definition(rel: str) -> str:
    """Return a fallback relation definition."""
    return f"The relation '{rel}' links a head entity to a tail entity in this biomedical KG."


@dataclass(frozen=True)
class ContextDiagnostics:
    """Counts describing context feasibility for a relation."""

    n_sampled: int
    n_head_deg0: int
    n_tail_deg0: int
    n_both_deg0: int
    n_ctx_feasible: int

    def to_row(self, rel: str) -> list[object]:
        """Convert the diagnostics to a CSV row."""
        rate = (self.n_ctx_feasible / self.n_sampled) if self.n_sampled else 0.0
        return [
            rel,
            self.n_sampled,
            self.n_head_deg0,
            self.n_tail_deg0,
            self.n_both_deg0,
            self.n_ctx_feasible,
            rate,
        ]


def compute_context_diagnostics(
    triples: Sequence[Triple], ctx_deg: Mapping[NodeId, int]
) -> ContextDiagnostics:
    """Compute context feasibility diagnostics for a set of triples."""
    n = len(triples)
    n_head0 = sum(1 for h, _r, _t in triples if ctx_deg.get(h, 0) == 0)
    n_tail0 = sum(1 for _h, _r, t in triples if ctx_deg.get(t, 0) == 0)
    n_both0 = sum(
        1 for h, _r, t in triples if ctx_deg.get(h, 0) == 0 and ctx_deg.get(t, 0) == 0
    )
    n_ok = sum(
        1 for h, _r, t in triples if ctx_deg.get(h, 0) > 0 and ctx_deg.get(t, 0) > 0
    )
    return ContextDiagnostics(
        n_sampled=n,
        n_head_deg0=n_head0,
        n_tail_deg0=n_tail0,
        n_both_deg0=n_both0,
        n_ctx_feasible=n_ok,
    )


@dataclass(frozen=True)
class EvalRecord:
    """A single evaluation record to be written to JSONL."""

    payload: dict[str, object]


class Evaluator:
    """Run Track-B evaluation and write per-example JSONL records."""

    def __init__(
        self,
        kg: KnowledgeGraph,
        sampler: CandidateSampler,
        prompt_builder: PromptBuilder,
        conditions: list[EvalCondition],
        regimes: list[CandidateRegime],
        max_gold: int = 1,
        gold_pos_map: Mapping[tuple[NodeId, str], set[NodeId]] | None = None,
        include_empty_context: bool = False,
        shuffle_seed_condition: str | None = None,
    ) -> None:
        """Initialize the evaluator."""
        self.kg = kg
        self.sampler = sampler
        self.prompt_builder = prompt_builder
        self.conditions = conditions
        self.regimes = regimes
        self.max_gold = max_gold
        self.gold_pos_map = gold_pos_map
        self.include_empty_context = include_empty_context
        # Name of the condition whose candidate orders every evaluated condition
        # borrows. None keeps the historical behaviour: each condition draws its
        # own permutations, because the seed includes the condition name. The
        # canonical candidate export (NAME_1HOPCTX, shuffle 0) never uses it.
        self.shuffle_seed_condition = shuffle_seed_condition

    def _extra_golds(self, triple: Triple, rng: DeterministicRng) -> list[NodeId]:
        """Return up to ``max_gold - 1`` additional gold tails for a triple.

        Extra golds are other tails positive for ``(head, relation)`` on the
        gold split (e.g. ``test``), excluding the primary gold. The candidate
        set is sorted for determinism, then shuffled with the supplied RNG so
        the choice is reproducible across runs.
        """
        if self.max_gold <= 1 or self.gold_pos_map is None:
            return []
        head, rel, t_gold = triple
        pos = self.gold_pos_map.get((head, rel), set())
        extra = sorted(p for p in pos if p != t_gold)
        if not extra:
            return []
        rng.shuffle(cast("MutableSequence[object]", extra))
        return extra[: self.max_gold - 1]

    def run(
        self,
        triples_by_rel: Mapping[str, list[Triple]],
        relations: Sequence[str],
        out_jsonl: Path | None,
        candidate_jsonl: Path,
        rel_defs: Mapping[str, str],
        seed: int,
        n_per_relation: int,
        n_shuffles: int,
        scoring_mode: ScoringMode,
        scorer_logprobs: LangChainLLMScorer | None,
        scorer_listwise: ListwiseLetterReranker | None,
        ctx_deg: Mapping[NodeId, int],
        verbose: bool,
        dry_run: bool,
        file_mode: str = "w",
        skip_keys: frozenset[tuple[str, str, str]] = frozenset(),
    ) -> dict[str, ContextDiagnostics]:
        """Run evaluation, write candidate JSONL, and optionally write result
        JSONL."""
        ctx_diag: dict[str, ContextDiagnostics] = {}
        out_cm = (
            out_jsonl.open(file_mode, encoding="utf-8")
            if (not dry_run and out_jsonl is not None)
            else nullcontext(None)
        )
        with (
            candidate_jsonl.open(file_mode, encoding="utf-8") as f_candidates,
            out_cm as f_out,
        ):
            for rel in relations:
                triples = list(triples_by_rel.get(rel, []))
                if not triples:
                    continue
                rng_rel = DeterministicRng(seed_bytes(seed, "rel", rel))
                rng_rel.shuffle(cast("MutableSequence[object]", triples))
                triples = triples[:n_per_relation]
                ctx_diag[rel] = compute_context_diagnostics(triples, ctx_deg)
                for regime in self.regimes:
                    self._run_relation(
                        f_out=f_out,
                        f_candidates=f_candidates,
                        rel=rel,
                        triples=triples,
                        regime=regime,
                        rel_defs=rel_defs,
                        seed=seed,
                        n_shuffles=n_shuffles,
                        scoring_mode=scoring_mode,
                        scorer_logprobs=scorer_logprobs,
                        scorer_listwise=scorer_listwise,
                        ctx_deg=ctx_deg,
                        verbose=verbose,
                        dry_run=dry_run,
                        skip_keys=skip_keys,
                    )
        return ctx_diag

    def _run_relation(
        self,
        *,
        f_out,
        f_candidates,
        rel: str,
        triples: Sequence[Triple],
        regime: CandidateRegime,
        rel_defs: Mapping[str, str],
        seed: int,
        n_shuffles: int,
        scoring_mode: ScoringMode,
        scorer_logprobs: LangChainLLMScorer | None,
        scorer_listwise: ListwiseLetterReranker | None,
        ctx_deg: Mapping[NodeId, int],
        verbose: bool,
        dry_run: bool,
        skip_keys: frozenset[tuple[str, str, str]] = frozenset(),
    ) -> None:
        n = len(triples)
        t_rel_start = time.monotonic()
        print(f"{_ts()} START rel={rel} regime={regime.name} n_triples={n}", flush=True)
        n_err_total = 0
        for i, triple in enumerate(
            tqdm(triples, desc=f"{rel}::{regime.name}", leave=False)
        ):
            head_n, rel_n, tgold_n = triple
            if (rel, regime.name, f"{head_n}|{rel_n}|{tgold_n}") in skip_keys:
                continue
            t0 = time.monotonic()
            candidate_payload, records = self._evaluate_triple(
                triple=triple,
                rel_name=rel,
                regime=regime,
                rel_defs=rel_defs,
                seed=seed,
                n_shuffles=n_shuffles,
                scoring_mode=scoring_mode,
                scorer_logprobs=scorer_logprobs,
                scorer_listwise=scorer_listwise,
                ctx_deg=ctx_deg,
                verbose=verbose,
                dry_run=dry_run,
            )
            triple_elapsed = time.monotonic() - t0
            n_err = sum(1 for r in records if "error" in r.payload)
            n_err_total += n_err
            n_ok = len(records) - n_err
            avg_rtok = sum(
                _extract_reasoning_tokens(r.payload.get("usage", {}))
                for r in records
                if "error" not in r.payload
            ) // max(n_ok, 1)
            print(
                f"{_ts()} TRIPLE {i + 1}/{n}"
                f" rel={rel} regime={regime.name}"
                f" elapsed={triple_elapsed:.1f}s calls={n_ok} err={n_err}"
                f" avg_rtok={avg_rtok}",
                flush=True,
            )
            f_candidates.write(json.dumps(candidate_payload) + "\n")
            f_candidates.flush()

            if f_out is not None:
                for rec in records:
                    f_out.write(json.dumps(rec.payload) + "\n")
                    f_out.flush()

        total_elapsed = time.monotonic() - t_rel_start
        print(
            f"{_ts()} DONE rel={rel} regime={regime.name}"
            f" n_triples={n} total_elapsed={total_elapsed:.1f}s err_total={n_err_total}",
            flush=True,
        )

    def _evaluate_triple(
        self,
        *,
        triple: Triple,
        rel_name: str,
        regime: CandidateRegime,
        rel_defs: Mapping[str, str],
        seed: int,
        n_shuffles: int,
        scoring_mode: ScoringMode,
        scorer_logprobs: LangChainLLMScorer | None,
        scorer_listwise: ListwiseLetterReranker | None,
        ctx_deg: Mapping[NodeId, int],
        verbose: bool,
        dry_run: bool,
    ) -> tuple[dict[str, object], list[EvalRecord]]:
        head, rel, t_gold = triple
        tail_t = node_type(t_gold)
        qid = f"{head}|{rel}|{t_gold}"
        ctx_feasible = (ctx_deg.get(head, 0) > 0) and (ctx_deg.get(t_gold, 0) > 0)
        rel_def = rel_defs.get(rel, default_relation_definition(rel))

        rng_cand = DeterministicRng(
            seed_bytes(seed, "cand", head, rel, t_gold, regime.name)
        )
        rng_gold = DeterministicRng(
            seed_bytes(seed, "gold", head, rel, t_gold, regime.name)
        )
        extra_golds = self._extra_golds(triple, rng_gold)
        try:
            base_candidate_set = self.sampler.sample(
                triple, regime, rng_cand, extra_golds=extra_golds
            )
        except (InsufficientNegativePoolError, KeyError, ValueError) as err:
            candidate_payload = self._build_candidate_error_payload(
                qid=qid,
                triple=triple,
                tail_type=tail_t,
                regime=regime,
                rel_definition=rel_def,
                ctx_feasible=ctx_feasible,
                err=err,
            )
            detail: dict[str, object] = {
                "relation": rel_name,
                "regime": regime.name,
                "qid": qid,
                "error": "candidate_sampling_failed",
                "error_type": type(err).__name__,
            }
            if isinstance(err, InsufficientNegativePoolError):
                detail["required"] = err.required
                detail["available"] = err.available
            return candidate_payload, ([] if dry_run else [EvalRecord(payload=detail)])

        candidate_payload = self._build_name_1hopctx_candidate_payload(
            qid=qid,
            triple=triple,
            tail_type=tail_t,
            regime=regime,
            rel_definition=rel_def,
            seed=seed,
            base_candidate_set=base_candidate_set,
            ctx_feasible=ctx_feasible,
            gold_tails=[t_gold, *extra_golds],
        )

        if dry_run:
            return candidate_payload, []

        records: list[EvalRecord] = []
        for cond in self._iter_conditions(ctx_feasible):
            for shuffle_idx in range(n_shuffles):
                rec = self._evaluate_shuffle(
                    rel_name=rel_name,
                    qid=qid,
                    triple=triple,
                    tail_type=tail_t,
                    regime=regime,
                    condition=cond,
                    rel_definition=rel_def,
                    seed=seed,
                    shuffle_idx=shuffle_idx,
                    base_candidate_set=base_candidate_set,
                    scoring_mode=scoring_mode,
                    scorer_logprobs=scorer_logprobs,
                    scorer_listwise=scorer_listwise,
                    verbose=verbose,
                    gold_tails=[t_gold, *extra_golds],
                )
                records.append(rec)
        return candidate_payload, records

    def _iter_conditions(self, ctx_feasible: bool) -> Iterable[EvalCondition]:
        for cond in self.conditions:
            if cond.use_context and not ctx_feasible and not self.include_empty_context:
                continue
            yield cond

    def _build_name_1hopctx_candidate_payload(
        self,
        *,
        qid: str,
        triple: Triple,
        tail_type: str,
        regime: CandidateRegime,
        rel_definition: str,
        seed: int,
        base_candidate_set: Sequence[NodeId],
        ctx_feasible: bool,
        gold_tails: Sequence[NodeId] | None = None,
    ) -> dict[str, object]:
        """Build one canonical NAME_1HOPCTX candidate-export record.

        This is exported once per `(qid, regime)` using the deterministic
        `NAME_1HOPCTX` / `shuffle=0` ordering. Context edge lists may be empty.
        """
        head, rel, t_gold = triple
        condition = COND_NAME_1HOPCTX
        shuffle_idx = 0

        rng_shuf = DeterministicRng(
            seed_bytes(
                seed,
                "shuf",
                shuffle_idx,
                head,
                rel,
                t_gold,
                regime.name,
                condition.name,
            )
        )
        cands = list(base_candidate_set)
        rng_shuf.shuffle(cast("MutableSequence[object]", cands))
        gold_pos = cands.index(t_gold)
        gold_letter = LETTERS_20[gold_pos]
        golds: list[NodeId] = [t_gold]
        for g in gold_tails or []:
            if g in cands and g not in golds:
                golds.append(g)
        gold_set = set(golds)
        gold_letters = [LETTERS_20[i] for i, c in enumerate(cands) if c in gold_set]

        extname_attr = self.prompt_builder.cfg.extname_attr
        name_opts = RenderOptions(
            use_placeholders=False,
            salt=self.prompt_builder.cfg.salt,
            extname_attr=extname_attr,
        )

        head_ctx_cfg = ContextLinesConfig(
            split_value=self.prompt_builder.cfg.ctx.split_for_context,
            cap=self.prompt_builder.cfg.ctx.head_cap,
            center_opts=name_opts,
            other_opts=name_opts,
        )
        cand_ctx_cfg = ContextLinesConfig(
            split_value=self.prompt_builder.cfg.ctx.split_for_context,
            cap=self.prompt_builder.cfg.ctx.candidate_cap,
            center_opts=name_opts,
            other_opts=name_opts,
        )

        head_context_edges = get_1hop_context_edge_records(
            self.kg,
            head,
            head_ctx_cfg,
            extname_attr,
        )
        gold_tail_context_edges = get_1hop_context_edge_records(
            self.kg,
            t_gold,
            cand_ctx_cfg,
            extname_attr,
        )

        return {
            "record_type": "candidate_set",
            "qid": qid,
            "relation": rel,
            "relation_definition": rel_definition,
            "tail_type": tail_type,
            "regime": regime.name,
            "condition": condition.name,
            "condition_use_context": condition.use_context,
            "condition_use_placeholders": condition.use_placeholders,
            "shuffle": shuffle_idx,
            "source_seed": seed,
            "context_split": self.prompt_builder.cfg.ctx.split_for_context,
            "original_ctx_feasible": ctx_feasible,
            "head": serialize_node(self.kg, head, extname_attr),
            "head_context_edges": head_context_edges,
            "gold_tail": serialize_node(self.kg, t_gold, extname_attr),
            "gold_tail_context_edges": gold_tail_context_edges,
            "gold_letter": gold_letter,
            "gold_tails": [serialize_node(self.kg, g, extname_attr) for g in golds],
            "gold_letters": gold_letters,
            "n_gold": len(golds),
            "base_candidates_unshuffled": [
                serialize_node(self.kg, cand, extname_attr)
                for cand in base_candidate_set
            ],
            "candidate_count": len(cands),
            "candidates": [
                {
                    "letter": LETTERS_20[i],
                    **serialize_node(self.kg, cand, extname_attr),
                    "is_gold": cand in gold_set,
                    "context_edges": get_1hop_context_edge_records(
                        self.kg,
                        cand,
                        cand_ctx_cfg,
                        extname_attr,
                    ),
                }
                for i, cand in enumerate(cands)
            ],
        }

    def _build_candidate_error_payload(
        self,
        *,
        qid: str,
        triple: Triple,
        tail_type: str,
        regime: CandidateRegime,
        rel_definition: str,
        ctx_feasible: bool,
        err: Exception,
    ) -> dict[str, object]:
        """Build a candidate-export line for candidate-sampling failures."""
        head, rel, t_gold = triple
        condition = COND_NAME_1HOPCTX
        extname_attr = self.prompt_builder.cfg.extname_attr
        name_opts = RenderOptions(
            use_placeholders=False,
            salt=self.prompt_builder.cfg.salt,
            extname_attr=extname_attr,
        )
        head_ctx_cfg = ContextLinesConfig(
            split_value=self.prompt_builder.cfg.ctx.split_for_context,
            cap=self.prompt_builder.cfg.ctx.head_cap,
            center_opts=name_opts,
            other_opts=name_opts,
        )
        cand_ctx_cfg = ContextLinesConfig(
            split_value=self.prompt_builder.cfg.ctx.split_for_context,
            cap=self.prompt_builder.cfg.ctx.candidate_cap,
            center_opts=name_opts,
            other_opts=name_opts,
        )

        payload: dict[str, object] = {
            "record_type": "candidate_sampling_error",
            "qid": qid,
            "relation": rel,
            "relation_definition": rel_definition,
            "tail_type": tail_type,
            "regime": regime.name,
            "condition": condition.name,
            "condition_use_context": condition.use_context,
            "condition_use_placeholders": condition.use_placeholders,
            "shuffle": 0,
            "context_split": self.prompt_builder.cfg.ctx.split_for_context,
            "original_ctx_feasible": ctx_feasible,
            "head": serialize_node(self.kg, head, extname_attr),
            "head_context_edges": get_1hop_context_edge_records(
                self.kg,
                head,
                head_ctx_cfg,
                extname_attr,
            ),
            "gold_tail": serialize_node(self.kg, t_gold, extname_attr),
            "gold_tail_context_edges": get_1hop_context_edge_records(
                self.kg,
                t_gold,
                cand_ctx_cfg,
                extname_attr,
            ),
            "candidates": [],
            "error": "candidate_sampling_failed",
            "error_type": type(err).__name__,
        }
        if isinstance(err, InsufficientNegativePoolError):
            payload["required"] = err.required
            payload["available"] = err.available
        return payload

    def _evaluate_shuffle(
        self,
        *,
        rel_name: str,
        qid: str,
        triple: Triple,
        tail_type: str,
        regime: CandidateRegime,
        condition: EvalCondition,
        rel_definition: str,
        seed: int,
        shuffle_idx: int,
        base_candidate_set: list[NodeId],
        scoring_mode: ScoringMode,
        scorer_logprobs: LangChainLLMScorer | None,
        scorer_listwise: ListwiseLetterReranker | None,
        verbose: bool,
        gold_tails: Sequence[NodeId] | None = None,
        frozen_head_context: list[FrozenContextEdge] | None = None,
        frozen_candidate_context: Mapping[NodeId, list[FrozenContextEdge]]
        | None = None,
    ) -> EvalRecord:
        head, rel, t_gold = triple
        rng_shuf = DeterministicRng(
            seed_bytes(
                seed,
                "shuf",
                shuffle_idx,
                head,
                rel,
                t_gold,
                regime.name,
                self.shuffle_seed_condition or condition.name,
            )
        )
        cands = list(base_candidate_set)
        rng_shuf.shuffle(cast("MutableSequence[object]", cands))
        gold_pos = cands.index(t_gold)
        gold_letter = LETTERS_20[gold_pos]
        golds: list[NodeId] = [t_gold]
        for g in gold_tails or []:
            if g in cands and g not in golds:
                golds.append(g)
        gold_letters = [LETTERS_20[cands.index(g)] for g in golds]
        req = PromptRequest(
            head=head,
            rel=rel,
            tail_type=tail_type,
            candidates_in_label_order=cands,
            rel_definition=rel_definition,
            condition=condition,
            frozen_head_context=frozen_head_context,
            frozen_candidate_context=frozen_candidate_context,
        )
        if scoring_mode == "logprobs":
            if scorer_logprobs is None:
                msg = "scorer_logprobs must be provided for logprobs mode."
                raise ValueError(msg)
            return self._score_logprobs(
                rel_name=rel_name,
                qid=qid,
                regime=regime,
                condition=condition,
                shuffle_idx=shuffle_idx,
                gold_letter=gold_letter,
                gold_letters=gold_letters,
                scorer=scorer_logprobs,
                prompt_req=req,
                verbose=verbose,
            )
        if scorer_listwise is None:
            msg = "scorer_listwise must be provided for listwise mode."
            raise ValueError(msg)
        return self._score_listwise(
            rel_name=rel_name,
            qid=qid,
            regime=regime,
            condition=condition,
            shuffle_idx=shuffle_idx,
            gold_letter=gold_letter,
            gold_letters=gold_letters,
            reranker=scorer_listwise,
            prompt_req=req,
            verbose=verbose,
        )

    def _score_logprobs(
        self,
        *,
        rel_name: str,
        qid: str,
        regime: CandidateRegime,
        condition: EvalCondition,
        shuffle_idx: int,
        gold_letter: str,
        scorer: LangChainLLMScorer,
        prompt_req: PromptRequest,
        verbose: bool,
        gold_letters: Sequence[str] | None = None,
    ) -> EvalRecord:
        prompt = self.prompt_builder.build_classifier_prompt(prompt_req)
        if verbose:
            print(prompt)
        t0_llm = time.monotonic()
        try:
            out_text, letter_lp, usage = scorer.score_letters(prompt)
        except (RuntimeError, ValueError, OSError, openai.APIError) as err:
            payload: dict[str, object] = {
                "relation": rel_name,
                "regime": regime.name,
                "condition": condition.name,
                "qid": qid,
                "shuffle": shuffle_idx,
                "error": "llm_failed",
                "error_type": type(err).__name__,
                "error_message": str(err)[:500],
            }
            if isinstance(err, openai.APIStatusError):
                payload["http_status"] = err.status_code
            return EvalRecord(payload=payload)
        llm_elapsed = time.monotonic() - t0_llm
        pred_letter = (out_text or "")[:1]
        floor = (min(letter_lp.values()) - 1e-6) if letter_lp else DEFAULT_FLOOR_LOGPROB
        letter_scores: dict[str, float] = {
            letter: letter_lp.get(letter, floor) for letter in LETTERS_20
        }
        present_letters = sum(1 for letter in LETTERS_20 if letter in letter_lp)
        gold_metrics = summarize_gold_metrics(
            compute_filtered_ranks(letter_scores, list(gold_letters or [gold_letter])),
            gold_letter,
        )
        payload2: dict[str, object] = {
            "relation": rel_name,
            "regime": regime.name,
            "condition": condition.name,
            "qid": qid,
            "shuffle": shuffle_idx,
            "gold_letter": gold_letter,
            "pred_letter": pred_letter,
            **gold_metrics,
            "label_coverage": present_letters / float(N_CANDIDATES),
            "llm_elapsed_s": round(llm_elapsed, 2),
            "reasoning_tokens": _extract_reasoning_tokens(usage),
            "usage": usage,
        }
        return EvalRecord(payload=payload2)

    def _score_listwise(
        self,
        *,
        rel_name: str,
        qid: str,
        regime: CandidateRegime,
        condition: EvalCondition,
        shuffle_idx: int,
        gold_letter: str,
        reranker: ListwiseLetterReranker,
        prompt_req: PromptRequest,
        verbose: bool,
        gold_letters: Sequence[str] | None = None,
    ) -> EvalRecord:
        prompt = self.prompt_builder.build_listwise_prompt(prompt_req)
        if verbose:
            print(prompt)
        t0_llm = time.monotonic()
        try:
            obj, response_str, usage = reranker.rerank(prompt)
        except (RuntimeError, ValueError, OSError, openai.APIError) as err:
            payload: dict[str, object] = {
                "relation": rel_name,
                "regime": regime.name,
                "condition": condition.name,
                "qid": qid,
                "shuffle": shuffle_idx,
                "error": "llm_failed",
                "error_type": type(err).__name__,
                "error_message": str(err)[:500],
            }
            if isinstance(err, openai.APIStatusError):
                payload["http_status"] = err.status_code
            return EvalRecord(payload=payload)
        llm_elapsed = time.monotonic() - t0_llm
        if obj is None:
            payload = {
                "relation": rel_name,
                "regime": regime.name,
                "condition": condition.name,
                "qid": qid,
                "shuffle": shuffle_idx,
                "error": "invalid_json",
                "unparsed_text": response_str[:500],
                "usage": usage,
            }
            return EvalRecord(payload=payload)
        ranking, repaired = repair_letter_ranking(obj.get("ranking"))
        choice = normalize_letter_item(obj.get("choice"))
        if choice != ranking[0]:
            repaired = True
            choice = ranking[0]
        conf_obj = obj.get("confidence")
        conf: float | None = None
        if isinstance(conf_obj, (float, int)):
            val = float(conf_obj)
            if 0.0 <= val <= 1.0:
                conf = val
        letter_scores = {
            letter: float(len(ranking) - idx) for idx, letter in enumerate(ranking)
        }
        gold_metrics = summarize_gold_metrics(
            compute_filtered_ranks(letter_scores, list(gold_letters or [gold_letter])),
            gold_letter,
        )
        payload2: dict[str, object] = {
            "relation": rel_name,
            "regime": regime.name,
            "condition": condition.name,
            "qid": qid,
            "shuffle": shuffle_idx,
            "gold_letter": gold_letter,
            "pred_letter": choice,
            "confidence": conf,
            "repaired": repaired,
            "prompt_variant": getattr(reranker, "system_prompt_variant", "strict"),
            "mask_neighbours": condition.mask_neighbours,
            "shuffle_seed_condition": self.shuffle_seed_condition or condition.name,
            **gold_metrics,
            "label_coverage": 1.0,
            "llm_elapsed_s": round(llm_elapsed, 2),
            "reasoning_tokens": _extract_reasoning_tokens(usage),
            "usage": usage,
            "obj": obj,
        }
        return EvalRecord(payload=payload2)

    def run_from_candidate_inputs(
        self,
        candidates_by_rel: Mapping[str, list[CandidateSetInput]],
        relations: Sequence[str],
        out_jsonl: Path | None,
        rel_defs: Mapping[str, str],
        seed: int,
        n_shuffles: int,
        scoring_mode: ScoringMode,
        scorer_logprobs: LangChainLLMScorer | None,
        scorer_listwise: ListwiseLetterReranker | None,
        ctx_deg: Mapping[NodeId, int],
        verbose: bool,
        dry_run: bool,
        file_mode: str = "w",
        skip_keys: frozenset[tuple[str, str, str]] = frozenset(),
    ) -> dict[str, ContextDiagnostics]:
        """Run evaluation from pre-generated candidate JSONL."""
        ctx_diag: dict[str, ContextDiagnostics] = {}

        out_cm = (
            out_jsonl.open(file_mode, encoding="utf-8")
            if (not dry_run and out_jsonl is not None)
            else nullcontext(None)
        )

        with out_cm as f_out:
            for rel in relations:
                items = list(candidates_by_rel.get(rel, []))
                if not items:
                    continue

                triples = unique_triples_in_order(item.triple for item in items)
                ctx_diag[rel] = compute_context_diagnostics(triples, ctx_deg)

                n = len(items)
                t_rel_start = time.monotonic()
                print(f"{_ts()} START rel={rel} n_items={n}", flush=True)
                n_err_total = 0

                for idx, item in enumerate(
                    tqdm(items, desc=f"{rel}::candidate_jsonl", leave=False)
                ):
                    if dry_run:
                        continue
                    if (item.relation, item.regime.name, item.qid) in skip_keys:
                        continue

                    rel_definition = rel_defs.get(
                        item.relation, item.relation_definition
                    )

                    t0 = time.monotonic()
                    item_records: list[EvalRecord] = []
                    for cond in self._iter_conditions(item.ctx_feasible):
                        for shuffle_idx in range(n_shuffles):
                            rec = self._evaluate_shuffle(
                                rel_name=item.relation,
                                qid=item.qid,
                                triple=item.triple,
                                tail_type=item.tail_type,
                                regime=item.regime,
                                condition=cond,
                                rel_definition=rel_definition,
                                seed=seed,
                                shuffle_idx=shuffle_idx,
                                base_candidate_set=list(item.base_candidate_set),
                                scoring_mode=scoring_mode,
                                scorer_logprobs=scorer_logprobs,
                                scorer_listwise=scorer_listwise,
                                verbose=verbose,
                                gold_tails=list(item.gold_tails),
                                frozen_head_context=item.head_context_lines,
                                frozen_candidate_context=item.candidate_context_lines,
                            )
                            item_records.append(rec)
                            if f_out is not None:
                                f_out.write(json.dumps(rec.payload) + "\n")
                                f_out.flush()

                    item_elapsed = time.monotonic() - t0
                    n_err = sum(1 for r in item_records if "error" in r.payload)
                    n_err_total += n_err
                    n_ok = len(item_records) - n_err
                    avg_rtok = sum(
                        _extract_reasoning_tokens(r.payload.get("usage", {}))
                        for r in item_records
                        if "error" not in r.payload
                    ) // max(n_ok, 1)
                    print(
                        f"{_ts()} ITEM {idx + 1}/{n}"
                        f" rel={rel}"
                        f" elapsed={item_elapsed:.1f}s calls={n_ok} err={n_err}"
                        f" avg_rtok={avg_rtok}",
                        flush=True,
                    )

                total_elapsed = time.monotonic() - t_rel_start
                print(
                    f"{_ts()} DONE rel={rel}"
                    f" n_items={n} total_elapsed={total_elapsed:.1f}s err_total={n_err_total}",
                    flush=True,
                )

        return ctx_diag


def summarize_jsonl_to_csv(jsonl_path: Path, csv_path: Path) -> None:
    """Summarize per-example JSONL into a metrics CSV."""
    agg: dict[tuple[str, str, str], dict[str, float]] = {}
    counts: dict[tuple[str, str, str], int] = {}
    with jsonl_path.open(encoding="utf-8") as f_in:
        for line in f_in:
            raw = json.loads(line)
            if not isinstance(raw, dict):
                continue
            x = cast("dict[str, object]", raw)
            if "error" in x:
                continue
            rel = x.get("relation")
            regime_name = x.get("regime")
            cond_name = x.get("condition")
            if (
                not isinstance(rel, str)
                or not isinstance(regime_name, str)
                or not isinstance(cond_name, str)
            ):
                continue
            key = (rel, regime_name, cond_name)
            counts[key] = counts.get(key, 0) + 1
            a = agg.setdefault(
                key,
                {"rr": 0.0, "h1": 0.0, "h3": 0.0, "h10": 0.0, "cov": 0.0},
            )
            rr = x.get("rr")
            if isinstance(rr, (float, int)):
                a["rr"] += float(rr)
            for k in HITS_AT_VALUES:
                hk = x.get(f"hits@{k}")
                if isinstance(hk, (float, int)):
                    a[f"h{k}"] += float(hk)
            cov = x.get("label_coverage")
            if isinstance(cov, (float, int)):
                a["cov"] += float(cov)
    with csv_path.open("w", newline="", encoding="utf-8") as f_sum:
        w = csv.writer(f_sum)
        w.writerow(
            [
                "relation",
                "regime",
                "condition",
                "n",
                "MRR@20",
                "Hits@1",
                "Hits@3",
                "Hits@10",
                "mean_label_coverage",
            ]
        )
        for (rel, regime_name, cond_name), sums in sorted(agg.items()):
            n = counts.get((rel, regime_name, cond_name), 0)
            w.writerow(
                [
                    rel,
                    regime_name,
                    cond_name,
                    n,
                    (sums["rr"] / n) if n else 0.0,
                    (sums["h1"] / n) if n else 0.0,
                    (sums["h3"] / n) if n else 0.0,
                    (sums["h10"] / n) if n else 0.0,
                    (sums["cov"] / n) if n else 0.0,
                ]
            )


def write_ctx_csv(ctx_csv: Path, ctx_diag: Mapping[str, ContextDiagnostics]) -> None:
    """Write per-relation context feasibility diagnostics to CSV."""
    with ctx_csv.open("w", newline="", encoding="utf-8") as f_ctx:
        w = csv.writer(f_ctx)
        w.writerow(
            [
                "relation",
                "n_sampled",
                "n_head_deg0",
                "n_tail_deg0",
                "n_both_deg0",
                "n_ctx_feasible",
                "ctx_feasible_rate",
            ]
        )
        for rel, d in sorted(ctx_diag.items()):
            w.writerow(d.to_row(rel))


def compute_split_positive_tails(
    kg: KnowledgeGraph,
    split_value: str = "test",
) -> dict[tuple[NodeId, str], set[NodeId]]:
    """Map ``(head, relation)`` to tails positive on a given edge split.

    Used to source additional gold tails for multi-gold candidate sets: every
    other tail that is a positive for the same ``(head, relation)`` on
    ``split_value`` (typically ``test``) is eligible as an extra gold.
    """
    out: dict[tuple[NodeId, str], set[NodeId]] = {}
    for head, tail, data in kg.edges(data=True):
        if data.get("split") != split_value:
            continue
        rel = data.get("type")
        if not isinstance(rel, str):
            continue
        out.setdefault((cast("NodeId", head), rel), set()).add(cast("NodeId", tail))
    return out


ResumeKey: TypeAlias = tuple[str, str, str]


def _resume_key(row: Mapping[str, object]) -> ResumeKey | None:
    """Return the ``(relation, regime, qid)`` identity of a JSONL record."""
    rel = row.get("relation")
    regime = row.get("regime")
    qid = row.get("qid")
    if isinstance(rel, str) and isinstance(regime, str) and isinstance(qid, str):
        return (rel, regime, qid)
    return None


@dataclass(frozen=True)
class ResumeState:
    """Completed ``(relation, regime, qid)`` keys recovered for a resumed
    run."""

    complete_keys: frozenset[ResumeKey]


def _ordered_result_keys(results_path: Path) -> list[ResumeKey]:
    """Return the distinct resume keys in first-seen order from a JSONL
    file."""
    ordered: list[ResumeKey] = []
    seen: set[ResumeKey] = set()
    with results_path.open(encoding="utf-8") as f_in:
        for line in f_in:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except json.JSONDecodeError:
                continue
            key = _resume_key(row) if isinstance(row, Mapping) else None
            if key is not None and key not in seen:
                seen.add(key)
                ordered.append(key)
    return ordered


def _filter_jsonl_keep_keys(path: Path, keep: frozenset[ResumeKey]) -> None:
    """Rewrite a JSONL file in place, keeping only rows whose key is in
    ``keep``."""
    kept: list[str] = []
    with path.open(encoding="utf-8") as f_in:
        for line in f_in:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, Mapping) and _resume_key(rec) in keep:
                kept.append(s)
    with path.open("w", encoding="utf-8") as f_out:
        f_out.write("".join(s + "\n" for s in kept))


def load_resume_state(
    results_path: Path,
    candidate_path: Path | None = None,
) -> ResumeState:
    """Recover completed work for a resumed run and trim partial trailing rows.

    Treat every ``(relation, regime, qid)`` key in ``results_path`` as complete
    except the final one, which may have been written only partially before an
    interruption. Because rows are appended and flushed sequentially, only the
    last key can be incomplete. Partial trailing rows are dropped from
    ``results_path`` (and ``candidate_path`` when given) so the resumed run
    re-evaluates that key without producing duplicate records.
    """
    if not results_path.exists():
        return ResumeState(frozenset())
    ordered_keys = _ordered_result_keys(results_path)
    if not ordered_keys:
        return ResumeState(frozenset())
    complete = frozenset(ordered_keys[:-1])
    _filter_jsonl_keep_keys(results_path, complete)
    if candidate_path is not None and candidate_path.exists():
        _filter_jsonl_keep_keys(candidate_path, complete)
    print(
        f"[resume] {len(complete)} completed (relation, regime, qid) key(s); "
        f"re-evaluating last partial key {ordered_keys[-1]}.",
        flush=True,
    )
    return ResumeState(complete)


def _resume_setup(
    args: CLIArgs,
    paths: OutputPaths,
    *,
    sampling: bool,
) -> tuple[frozenset[ResumeKey], str]:
    """Return ``(skip_keys, file_mode)`` honoring the ``--resume`` flag."""
    if not (args.resume and not args.dry_run):
        return frozenset(), "w"
    candidate_path = paths.candidate_jsonl_path if sampling else None
    state = load_resume_state(paths.jsonl_path, candidate_path=candidate_path)
    return state.complete_keys, "a"


def mirror_candidate_jsonl_input(
    source: Path,
    dest: Path,
    *,
    head_context_cap: int | None = None,
    candidate_context_cap: int | None = None,
) -> None:
    """Copy candidate records while mirroring the context actually evaluated.

    When ``--candidate-jsonl-in`` is used, the evaluator reads candidates from
    ``source`` but otherwise never writes ``dest`` (only the sampling branch
    does), leaving a run's own ``llm_trackb_candidates.jsonl`` stale or absent.
    Applying the active prefix caps keeps the output directory self-consistent
    with ``llm_trackb_results.jsonl`` when a high-cap frozen source is reused.
    """
    if source.resolve() == dest.resolve():
        return
    with (
        source.open(encoding="utf-8") as f_in,
        dest.open("w", encoding="utf-8") as f_out,
    ):
        for line in f_in:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(record, dict)
                and record.get("record_type") == "candidate_set"
            ):
                head_context = list(record.get("head_context_edges") or [])[
                    :head_context_cap
                ]
                candidates = []
                for candidate in record.get("candidates") or []:
                    updated_candidate = dict(candidate)
                    updated_candidate["context_edges"] = list(
                        candidate.get("context_edges") or []
                    )[:candidate_context_cap]
                    candidates.append(updated_candidate)
                updated_record = dict(record)
                updated_record["head_context_edges"] = head_context
                updated_record["candidates"] = candidates
                updated_record["original_ctx_feasible"] = bool(
                    head_context
                    and all(candidate["context_edges"] for candidate in candidates)
                )
                evidence_for_hash = [
                    [
                        str(candidate["node_id"][0]),
                        str(candidate["node_id"][1]),
                        candidate["context_edges"],
                    ]
                    for candidate in sorted(
                        candidates,
                        key=lambda item: (
                            str(item["node_id"][0]),
                            str(item["node_id"][1]),
                        ),
                    )
                ]
                evidence_json = json.dumps(
                    [head_context, evidence_for_hash],
                    sort_keys=True,
                    separators=(",", ":"),
                )
                updated_record["evidence_edge_hash"] = sha256_hex(evidence_json)
                f_out.write(json.dumps(updated_record, sort_keys=True) + "\n")


def main() -> None:
    """Run the Track-B evaluation entrypoint."""
    args = parse_args()
    paths = prepare_output_paths(args.out_dir)

    exclude_relations = load_exclude_relations(args.exclude_relations_json)
    rel_defs = load_relation_definitions(args.relation_definitions_json)

    kg: KnowledgeGraph = KnowledgeGraph.import_graph(str(args.kg_path))
    nodes_by_type = build_nodes_by_type(kg)
    pos_cache = PositiveTailCache(kg)

    ctx_split = "train"
    ctx_deg = compute_split_degree(kg, ctx_split)

    scorer_logprobs: LangChainLLMScorer | None = None
    scorer_listwise: ListwiseLetterReranker | None = None
    if not args.dry_run:
        api_key = resolve_api_key(args.api_key)
        endpoint = LLMEndpointConfig(
            model=args.model,
            base_url=args.base_url,
            api_key=api_key,
            temperature=args.temperature,
            request_timeout=args.request_timeout,
            reasoning_effort=args.reasoning_effort,
            max_completion_tokens=args.max_completion_tokens,
            system_prompt_variant=args.system_prompt_variant,
        )
        if args.scoring_mode == "logprobs":
            scorer_logprobs = LangChainLLMScorer(
                endpoint,
                LogprobConfig(
                    top_logprobs=TOP_LOGPROBS,
                    stop=["\n"],
                ),
            )
        else:
            scorer_listwise = ListwiseLetterReranker(endpoint)

    prompt_builder = PromptBuilder(
        kg,
        PromptBuilderConfig(
            salt=args.placeholder_salt,
            extname_attr=args.extname_attr,
            ctx=PromptContextConfig(
                split_for_context="train",
                head_cap=args.kh,
                candidate_cap=args.kc,
            ),
        ),
    )

    sampler = CandidateSampler(
        kg,
        nodes_by_type,
        pos_cache,
        CandidateSamplerConfig(
            ctx_degree=ctx_deg,
            hop_search=HopSearchConfig(
                split_value="train",
                max_neighbors_per_node=args.max_neighbors_per_node,
                max_visited=args.max_visited,
            ),
            split_for_hardness="train",
        ),
    )

    all_conditions = [
        COND_NAME_NOCTX,
        COND_NAME_1HOPCTX,
        COND_PH_1HOPCTX,
        COND_PH_NOCTX,
    ]
    # Conditions that exist but are not part of the default run.
    known_conditions = [*all_conditions, COND_PHALL_1HOPCTX]
    if args.conditions:
        wanted = {
            name.strip().upper() for name in args.conditions.split(",") if name.strip()
        }
        unknown = wanted - {cond.name for cond in known_conditions}
        if unknown:
            msg = f"Unknown condition(s): {sorted(unknown)}"
            raise SystemExit(msg)
        conditions = [cond for cond in known_conditions if cond.name in wanted]
        print(f"[conditions] restricted to {[c.name for c in conditions]}")
    else:
        conditions = all_conditions
    print(
        f"[prompt] system prompt variant={args.system_prompt_variant!r}; "
        f"shuffle seed condition={args.shuffle_seed_condition or 'own condition name'}"
    )
    regimes = [REGIME_RAND] + ([REGIME_MIXED] if args.do_mixed else [])

    gold_pos_map = (
        compute_split_positive_tails(kg, args.gold_split) if args.max_gold > 1 else None
    )
    evaluator = Evaluator(
        kg=kg,
        sampler=sampler,
        prompt_builder=prompt_builder,
        conditions=conditions,
        regimes=regimes,
        max_gold=args.max_gold,
        gold_pos_map=gold_pos_map,
        include_empty_context=args.include_empty_context,
        shuffle_seed_condition=args.shuffle_seed_condition,
    )

    if args.candidate_jsonl_in is None:
        relations = select_top_relations(
            kg, n_relations=args.n_relations, exclude_relations=exclude_relations
        )
        test_triples_by_rel = collect_test_triples(kg, relations)
        print([(k, len(v)) for k, v in test_triples_by_rel.items()])

        skip_keys, file_mode = _resume_setup(args, paths, sampling=True)

        ctx_diag = evaluator.run(
            triples_by_rel=test_triples_by_rel,
            relations=relations,
            out_jsonl=None if args.dry_run else paths.jsonl_path,
            candidate_jsonl=paths.candidate_jsonl_path,
            rel_defs=rel_defs,
            seed=args.seed,
            n_per_relation=args.n_per_relation,
            n_shuffles=args.n_shuffles,
            scoring_mode=args.scoring_mode,
            scorer_logprobs=scorer_logprobs,
            scorer_listwise=scorer_listwise,
            ctx_deg=ctx_deg,
            verbose=args.verbose,
            dry_run=args.dry_run,
            file_mode=file_mode,
            skip_keys=skip_keys,
        )

        write_ctx_csv(paths.ctx_csv_path, ctx_diag)
        print(f"Wrote ctx feasibility CSV: {paths.ctx_csv_path}")
        print(f"Wrote candidate JSONL:     {paths.candidate_jsonl_path}")

        if args.dry_run:
            print("Dry run enabled; skipped LLM inference and summary generation.")
            return
    else:
        candidates_by_rel, relations = load_candidate_jsonl_input(
            args.candidate_jsonl_in,
            fallback_seed=args.seed,
            head_context_cap=args.kh,
            candidate_context_cap=args.kc,
        )
        print([(k, len(candidates_by_rel.get(k, []))) for k in relations])

        skip_keys, file_mode = _resume_setup(args, paths, sampling=False)

        if file_mode == "w":
            mirror_candidate_jsonl_input(
                args.candidate_jsonl_in,
                paths.candidate_jsonl_path,
                head_context_cap=args.kh,
                candidate_context_cap=args.kc,
            )
            print(f"Wrote candidate JSONL:     {paths.candidate_jsonl_path}")

        ctx_diag = evaluator.run_from_candidate_inputs(
            candidates_by_rel=candidates_by_rel,
            relations=relations,
            out_jsonl=None if args.dry_run else paths.jsonl_path,
            rel_defs=rel_defs,
            seed=args.seed,
            n_shuffles=args.n_shuffles,
            scoring_mode=args.scoring_mode,
            scorer_logprobs=scorer_logprobs,
            scorer_listwise=scorer_listwise,
            ctx_deg=ctx_deg,
            verbose=args.verbose,
            dry_run=args.dry_run,
            file_mode=file_mode,
            skip_keys=skip_keys,
        )

        write_ctx_csv(paths.ctx_csv_path, ctx_diag)
        print(f"Wrote ctx feasibility CSV: {paths.ctx_csv_path}")
        print(f"Used candidate JSONL input: {args.candidate_jsonl_in}")

        if args.dry_run:
            print(
                "Dry run enabled; validated candidate JSONL and skipped LLM inference."
            )
            return

    summarize_jsonl_to_csv(paths.jsonl_path, paths.summary_csv_path)
    print(f"Wrote per-example JSONL:   {paths.jsonl_path}")
    print(f"Wrote summary CSV:         {paths.summary_csv_path}")


if __name__ == "__main__":
    main()
