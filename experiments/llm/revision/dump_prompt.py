"""Print the exact prompt the evaluator builds for one frozen record.

Why this exists
---------------
Reading the code statically, the placeholder conditions appear to reuse the
frozen bundle's ``rendered`` strings verbatim:

  * ``serialize_context_edge`` builds ``rendered`` with
    ``RenderOptions(use_placeholders=False)``, so the stored string carries real
    entity names;
  * ``_frozen_context_lines`` returns ``edge["rendered"]`` unchanged;
  * ``load_candidate_jsonl_input`` stores those strings on the item;
  * the evaluation loop passes the same ``head_context_lines`` and
    ``candidate_context_lines`` to every condition, including ``PH_*``;
  * ``build_listwise_prompt`` does ``lines.extend(cand_ctx)`` with no
    substitution, while the head and candidate *listings* go through
    ``render_node``, which does apply placeholders.

If that reading is right, a ``PH_1HOPCTX`` prompt shows placeholders in the
head and candidate listings and real names inside the context blocks. If it is
wrong, there is a substitution step this script will reveal. Either way the
question is settled by looking at one prompt rather than by argument.

This spends no API budget: it builds the prompt and prints it.

Usage
-----
python -m experiments.llm.revision.dump_prompt \
    --kg-path /path/to/ikraph_..._temporal-2000.pkl \
    --candidate-jsonl data/outputs/revision_v2/<bundle>/candidates_seed42_RAND.jsonl \
    --condition PH_1HOPCTX \
    --index 0

Outcome of that check (2026-09-21): the frozen-context path was fixed so that
placeholder conditions re-render each block from its endpoints. ``PH_1HOPCTX``
masks only the block's centre (neighbours keep their canonical names) and
``PHALL_1HOPCTX`` masks every entity. This script therefore reports two counts
for a placeholder prompt:

  * lines that contain the canonical name of the head or of any candidate
    (the entities under test). Expected 0 for PHALL_1HOPCTX; for PH_1HOPCTX
    the only legitimate source is an unmasked head--candidate edge, whose far
    endpoint is printed by name (Supplementary S6 counts those records);
  * lines that contain any canonical name at all, including neighbours.
    Expected 0 for PHALL_1HOPCTX; expected > 0 for PH_1HOPCTX by design.

Placeholders are ``E_`` followed by eight hexadecimal characters
(``make_placeholder``), not ``ENTITY_xx``; the earlier regex never matched.
Name matching is plain substring matching, so a short name that is a substring
of a longer one can produce a false positive; inspect the printed lines.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from knowledge_graph import KnowledgeGraph

from ..llm_trackb_eval_with_scoring_mode_refact import (
    COND_NAME_1HOPCTX,
    COND_NAME_NOCTX,
    COND_PH_1HOPCTX,
    COND_PH_NOCTX,
    COND_PHALL_1HOPCTX,
    PromptBuilder,
    PromptBuilderConfig,
    PromptContextConfig,
    PromptRequest,
    load_candidate_jsonl_input,
)

CONDITIONS = {
    "PH_1HOPCTX": COND_PH_1HOPCTX,
    "PH_NOCTX": COND_PH_NOCTX,
    "NAME_1HOPCTX": COND_NAME_1HOPCTX,
    "NAME_NOCTX": COND_NAME_NOCTX,
    "PHALL_1HOPCTX": COND_PHALL_1HOPCTX,
}

# make_placeholder() emits "E_" + the first eight hex characters of a salted hash.
PLACEHOLDER = re.compile(r"\bE_[0-9a-f]{8}\b")


def main() -> None:
    """Build and print one prompt, then flag any non-placeholder context
    strings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kg-path", type=Path, required=True)
    parser.add_argument("--candidate-jsonl", type=Path, required=True)
    parser.add_argument("--condition", default="PH_1HOPCTX", choices=sorted(CONDITIONS))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--kh", type=int, default=30)
    parser.add_argument("--kc", type=int, default=5)
    parser.add_argument("--salt", default="bench_salt_v1")
    parser.add_argument(
        "--builder", default="listwise", choices=["listwise", "classifier"]
    )
    parser.add_argument("--extname-attr", default=None)
    parser.add_argument("--split-for-context", default="train")
    args = parser.parse_args()

    kg = KnowledgeGraph.import_graph(str(args.kg_path))
    by_rel, relations = load_candidate_jsonl_input(
        args.candidate_jsonl,
        fallback_seed=42,
        head_context_cap=args.kh,
        candidate_context_cap=args.kc,
    )
    items = [item for rel in relations for item in by_rel[rel]]
    item = items[args.index]
    head, rel, gold = item.triple

    # Constructed the way the evaluator constructs it. The caps only matter for
    # the live-context path; frozen blocks are already truncated on load.
    cfg = PromptBuilderConfig(
        salt=args.salt,
        extname_attr=args.extname_attr,
        ctx=PromptContextConfig(
            split_for_context=args.split_for_context,
            head_cap=args.kh,
            candidate_cap=args.kc,
        ),
    )
    builder = PromptBuilder(kg, cfg)

    req = PromptRequest(
        head=head,
        rel=rel,
        tail_type=item.tail_type,
        candidates_in_label_order=list(item.base_candidate_set),
        rel_definition=item.relation_definition,
        condition=CONDITIONS[args.condition],
        frozen_head_context=item.head_context_lines,
        frozen_candidate_context=item.candidate_context_lines,
    )
    text = (
        builder.build_listwise_prompt(req)
        if args.builder == "listwise"
        else builder.build_classifier_prompt(req)
    )

    print(
        f"qid={item.qid}  relation={rel}  regime={item.regime.name}  "
        f"condition={args.condition}\n"
    )
    print(text)

    if args.condition.startswith("PH"):
        # Canonical names of the entities under test, and of every context endpoint.
        masked_names = {str(head[0])} | {str(c[0]) for c in item.base_candidate_set}
        neighbour_names: set[str] = set()
        for edge in item.head_context_lines or []:
            neighbour_names.update({str(edge.source[0]), str(edge.target[0])})
        for edges in (item.candidate_context_lines or {}).values():
            for edge in edges:
                neighbour_names.update({str(edge.source[0]), str(edge.target[0])})
        neighbour_names -= masked_names
        all_names = masked_names | neighbour_names

        lines = text.splitlines()
        context_lines = [line for line in lines if "-[" in line and "]->" in line]
        no_placeholder = [
            line for line in context_lines if not PLACEHOLDER.search(line)
        ]
        masked_hits = [
            line for line in lines if any(name in line for name in masked_names)
        ]
        any_hits = [line for line in lines if any(name in line for name in all_names)]

        print("\n" + "=" * 70)
        print(f"context lines in prompt                     : {len(context_lines)}")
        print(f"context lines with NO placeholder token     : {len(no_placeholder)}")
        print(f"lines naming the head or a candidate        : {len(masked_hits)}")
        print(f"lines naming any canonical entity           : {len(any_hits)}")
        if args.condition == "PHALL_1HOPCTX":
            print("expected for PHALL_1HOPCTX: 0 and 0 on the last two counts")
        else:
            print(
                "expected for PH_1HOPCTX: head/candidate names only via unmasked "
                "head-candidate edges (S6); neighbour names present by design"
            )
        for label, hits in (
            ("HEAD/CANDIDATE NAME", masked_hits),
            ("NO PLACEHOLDER", no_placeholder),
        ):
            if hits:
                print(f"\nFIRST LINES: {label}")
                for line in hits[:5]:
                    print(f"  {line}")
        if args.condition == "PHALL_1HOPCTX" and (masked_hits or any_hits):
            print("\nFAIL: a canonical name survived full masking; do not submit runs.")
            raise SystemExit(1)


if __name__ == "__main__":
    main()
