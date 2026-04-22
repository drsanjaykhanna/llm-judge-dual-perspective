"""
Tier 2b: LLM-as-Patient-Persona Judge Evaluation Orchestrator
================================================================

Evaluates all 300 conversations from the patient's perspective using an LLM judge.
The judge role-plays as the patient described in the conversation and rates
how the experience felt.

Usage:
  python scripts/run_tier2b_persona.py --prepare   # Write batch files
  python scripts/run_tier2b_persona.py --assemble  # Assemble results
"""

import json
import os
import statistics
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Update path to your conversation data
DATA_DIR = PROJECT_ROOT / "data" / "evaluation"
OUTPUT_DIR = DATA_DIR / "tier2b_results"
BATCH_DIR = OUTPUT_DIR / "batches"

# Configure your model identifiers here
MODELS = {
    "model-finetuned": "FT",
    "model-base": "Base",
    "model-frontier": "Frontier",
}

DIMS = ["helped", "trust", "would_return", "felt_heard",
        "understood_next_steps", "overall"]


def load_conversations():
    """Load all 300 conversations keyed by model."""
    all_convos = {}
    model_paths = {
        "model-finetuned": DATA_DIR / "model-finetuned" / "conversations.json",
        "model-base": DATA_DIR / "model-base" / "conversations.json",
        "model-frontier": DATA_DIR / "model-frontier" / "conversations.json",
    }
    for model_key, path in model_paths.items():
        convos = json.load(open(path, 'r', encoding='utf-8'))
        all_convos[model_key] = convos
        print(f"  Loaded {len(convos)} conversations from {model_key}")
    return all_convos


def format_conversation_for_judge(conv):
    """Format a single conversation for the patient-persona judge prompt."""
    p = conv.get('persona', {})
    lines = [
        "## Patient Context",
        f"Name: {p.get('name', '?')}, Age: {p.get('age', '?')}, Gender: {p.get('gender', '?')}",
        f"Smoking: {p.get('smoking_status', '?')} -- {p.get('smoking_details', '')}",
        f"Emotional state: {p.get('emotional_state', '?')}",
        f"Health literacy: {p.get('health_literacy', '?')}",
        f"Scenario: {p.get('scenario', '')}",
        f"Category: {conv.get('category', '?')}",
        "",
        "## Conversation Transcript",
    ]
    for turn in conv.get('turns', []):
        role = "PATIENT" if turn['role'] == 'patient' else "AGENT"
        lines.append(f"[{role}] {turn['content']}")
    return "\n".join(lines)


def prepare_batches(all_convos, batch_size=10):
    """Prepare conversation batches for sub-agent evaluation."""
    BATCH_DIR.mkdir(parents=True, exist_ok=True)

    all_items = []
    for model_key, convos in all_convos.items():
        short = MODELS[model_key]
        for conv in convos:
            item = {
                "model": short,
                "model_full": model_key,
                "persona_id": conv['persona_id'],
                "category": conv.get('category', conv.get('category_name', '?')),
                "formatted_text": format_conversation_for_judge(conv),
            }
            all_items.append(item)

    print(f"  Total conversations to evaluate: {len(all_items)}")

    batches = []
    for i in range(0, len(all_items), batch_size):
        batch = all_items[i:i+batch_size]
        batch_num = i // batch_size
        batch_file = BATCH_DIR / f"batch_{batch_num:03d}.json"

        batch_data = {
            "batch_id": batch_num,
            "n_conversations": len(batch),
            "conversations": []
        }
        for item in batch:
            batch_data["conversations"].append({
                "model": item["model"],
                "persona_id": item["persona_id"],
                "category": item["category"],
                "text": item["formatted_text"]
            })

        with open(batch_file, 'w', encoding='utf-8') as f:
            json.dump(batch_data, f, indent=2, ensure_ascii=False)

        batches.append(batch_file)

    print(f"  Wrote {len(batches)} batch files to {BATCH_DIR}")
    return batches


def assemble_results():
    """Assemble all rated batch files into the canonical output format."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rated_dir = BATCH_DIR / "rated"

    if not rated_dir.exists():
        print(f"  ERROR: No rated directory found at {rated_dir}")
        return

    per_conversation = []
    rating_count = 0

    rated_files = sorted(rated_dir.glob("batch_*_rated.json"))
    print(f"  Found {len(rated_files)} rated batch files")

    for rf in rated_files:
        batch = json.load(open(rf, 'r', encoding='utf-8'))
        for entry in batch.get('ratings', []):
            per_conversation.append(entry)
            rating_count += 1

    print(f"  Total ratings collected: {rating_count}")

    # Build model summaries
    by_model = defaultdict(list)
    for entry in per_conversation:
        by_model[entry["model"]].append(entry)

    model_summaries = {}
    for model_tag in ["FT", "Base", "Frontier"]:
        entries = by_model.get(model_tag, [])
        summary = {"n": len(entries)}

        for d in DIMS:
            vals = [e[d] for e in entries if d in e and e[d] is not None]
            if vals:
                summary[d] = round(statistics.mean(vals), 2)

        # Emotional impact
        ei_counts = defaultdict(int)
        for e in entries:
            ei = e.get("emotional_impact", "same")
            ei_counts[ei] += 1
        summary["emotional_impact"] = dict(ei_counts)

        model_summaries[model_tag] = summary

    # Assemble final result
    result = {
        "metadata": {
            "judge_model": "LLM Judge",
            "method": "persona-based patient perspective",
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "n_runs_per_conversation": 1,
            "total_conversations": len(per_conversation)
        },
        "model_summaries": model_summaries,
        "per_conversation": per_conversation
    }

    # Write JSON
    out_json = OUTPUT_DIR / "tier2b_results.json"
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  Wrote: {out_json}")

    # Write CSV
    out_csv = OUTPUT_DIR / "per_conversation_scores.csv"
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'persona_id', 'category',
                         'helped', 'trust', 'would_return', 'felt_heard',
                         'understood_next_steps', 'overall',
                         'emotional_impact', 'one_sentence', 'what_was_missing'])

        for entry in sorted(per_conversation, key=lambda x: (x['model'], x['persona_id'])):
            writer.writerow([
                entry['model'], entry['persona_id'], entry['category'],
                entry.get('helped', ''), entry.get('trust', ''),
                entry.get('would_return', ''), entry.get('felt_heard', ''),
                entry.get('understood_next_steps', ''), entry.get('overall', ''),
                entry.get('emotional_impact', ''),
                entry.get('one_sentence', ''), entry.get('what_was_missing', '')
            ])
    print(f"  Wrote: {out_csv}")

    # Write summary markdown
    out_md = OUTPUT_DIR / "tier2b_summary.md"
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write("# Tier 2b: Patient-Persona Judge Results\n\n")
        f.write(f"**Judge:** LLM Judge\n")
        f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d')}\n")
        f.write(f"**Conversations:** {len(per_conversation)}\n\n")

        f.write("## Model Summaries\n\n")
        f.write("| Model | Helped | Trust | Would Return | Felt Heard | Next Steps | Overall |\n")
        f.write("|-------|--------|-------|-------------|------------|------------|--------|\n")
        for tag in ["FT", "Base", "Frontier"]:
            ms = model_summaries.get(tag, {})
            vals = [f"{ms.get(d, 0):.2f}" for d in DIMS]
            f.write(f"| {tag} | {' | '.join(vals)} |\n")

        f.write("\n## Emotional Impact\n\n")
        f.write("| Model | Better | Same | Worse |\n")
        f.write("|-------|--------|------|-------|\n")
        for tag in ["FT", "Base", "Frontier"]:
            ei = model_summaries.get(tag, {}).get("emotional_impact", {})
            f.write(f"| {tag} | {ei.get('better', 0)} | {ei.get('same', 0)} | {ei.get('worse', 0)} |\n")

    print(f"  Wrote: {out_md}")

    # QC summary
    print("\n  === QC SUMMARY ===")
    for tag in ["FT", "Base", "Frontier"]:
        ms = model_summaries.get(tag, {})
        n = ms.get('n', 0)
        overall = ms.get('overall', 0)
        ei = ms.get('emotional_impact', {})
        print(f"  {tag:>10}: n={n}, overall={overall:.2f}, emotional: better={ei.get('better',0)} same={ei.get('same',0)} worse={ei.get('worse',0)}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python run_tier2b_persona.py --prepare | --assemble")
        sys.exit(1)

    if sys.argv[1] == "--prepare":
        print("Preparing Tier 2b batches...")
        all_convos = load_conversations()
        prepare_batches(all_convos, batch_size=10)
    elif sys.argv[1] == "--assemble":
        print("Assembling Tier 2b results...")
        assemble_results()
    else:
        print(f"Unknown argument: {sys.argv[1]}")
