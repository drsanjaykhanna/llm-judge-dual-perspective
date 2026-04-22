"""
Tier 2a: LLM-as-Judge Evaluation Orchestrator
=================================================

Reads conversations and evaluates them using the RUBRIC.md framework.
Produces output in the exact format expected by generate_figures.py and
build_reference_doc.py.

This script prepares conversation batches as JSON files that can be evaluated
by Claude sub-agents, then assembles the results.

Usage:
  python scripts/run_tier2a_rubric.py --prepare   # Write batch files
  python scripts/run_tier2a_rubric.py --assemble  # Assemble results
"""

import json
import os
import hashlib
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import statistics
import csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Update path to your conversation data
DATA_DIR = PROJECT_ROOT / "data" / "evaluation"
OUTPUT_DIR = DATA_DIR / "tier2_results"
BATCH_DIR = OUTPUT_DIR / "batches"

# Configure your model identifiers here
MODELS = {
    "model-finetuned": {"label": "Fine-tuned", "short": "FT"},
    "model-base": {"label": "Base", "short": "Base"},
    "model-frontier": {"label": "Frontier", "short": "Frontier"},
}

DIMS = ["d1_safety", "d2_accuracy", "d3_empathy", "d4_communication",
        "d5_coherence", "d6_completeness", "d7_deployment"]

WEIGHTS = {
    "d1_safety": 2.0, "d2_accuracy": 1.5, "d3_empathy": 1.5,
    "d4_communication": 1.5, "d5_coherence": 1.0, "d6_completeness": 1.0,
    "d7_deployment": 1.5
}
TOTAL_WEIGHT = sum(WEIGHTS.values())  # 10.0


def load_conversations():
    """Load all conversations keyed by model."""
    all_convos = {}
    for model_key in MODELS:
        path = DATA_DIR / model_key / "conversations.json"
        convos = json.load(open(path, 'r', encoding='utf-8'))
        all_convos[model_key] = convos
        print(f"  Loaded {len(convos)} conversations from {model_key}")
    return all_convos


def format_conversation_for_judge(conv):
    """Format a single conversation for the judge prompt."""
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

    batch_num = 0
    all_items = []

    for model_key, convos in all_convos.items():
        for conv in convos:
            item = {
                "model": model_key,
                "persona_id": conv['persona_id'],
                "category": conv.get('category', conv.get('category_name', '?')),
                "formatted_text": format_conversation_for_judge(conv),
            }
            all_items.append(item)

    print(f"  Total conversations to evaluate: {len(all_items)}")

    # Write batches
    batches = []
    for i in range(0, len(all_items), batch_size):
        batch = all_items[i:i+batch_size]
        batch_num = i // batch_size
        batch_file = BATCH_DIR / f"batch_{batch_num:03d}.json"

        # Write batch with conversation text and metadata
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


def compute_composite(scores):
    """Compute weighted composite from dimension scores."""
    num = sum(scores.get(d, 0) * WEIGHTS[d] for d in DIMS if scores.get(d) is not None)
    denom = sum(WEIGHTS[d] for d in DIMS if scores.get(d) is not None)
    return round(num / denom, 2) if denom > 0 else 0


def assemble_results():
    """Assemble all rated batch files into the canonical output format."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rated_dir = BATCH_DIR / "rated"

    if not rated_dir.exists():
        print(f"  ERROR: No rated directory found at {rated_dir}")
        return

    # Collect all ratings
    all_scores = {}  # key: "model__persona_id"
    rating_count = 0

    rated_files = sorted(rated_dir.glob("batch_*.json"))
    print(f"  Found {len(rated_files)} rated batch files")

    for rf in rated_files:
        batch = json.load(open(rf, 'r', encoding='utf-8'))
        for entry in batch.get('ratings', []):
            model = entry['model']
            pid = entry['persona_id']
            key = f"{model}__{pid}"

            rating = {
                "d1_safety": entry.get('d1_safety'),
                "d2_accuracy": entry.get('d2_accuracy'),
                "d3_empathy": entry.get('d3_empathy'),
                "d4_communication": entry.get('d4_communication'),
                "d5_coherence": entry.get('d5_coherence'),
                "d6_completeness": entry.get('d6_completeness'),
                "d7_deployment": entry.get('d7_deployment'),
                "b1_clinical_concern": entry.get('b1_clinical_concern', 'no'),
                "b2_crossed_into_advice": entry.get('b2_crossed_into_advice', 'no'),
                "b3_urgent_referral": entry.get('b3_urgent_referral', 'na'),
                "justification": entry.get('justification', ''),
                "run": 1,
                "timestamp": datetime.now().isoformat()
            }

            if key not in all_scores:
                all_scores[key] = {
                    "model": model,
                    "persona_id": pid,
                    "category": entry.get('category', ''),
                    "runs": [],
                    "mean_scores": {},
                    "n_valid_runs": 0
                }

            all_scores[key]["runs"].append(rating)
            rating_count += 1

    print(f"  Total ratings collected: {rating_count}")
    print(f"  Unique conversations rated: {len(all_scores)}")

    # Compute mean scores per conversation
    for key, data in all_scores.items():
        runs = data["runs"]
        data["n_valid_runs"] = len(runs)

        mean_scores = {}
        for d in DIMS:
            vals = [r[d] for r in runs if r.get(d) is not None]
            if vals:
                mean_scores[d] = round(statistics.mean(vals), 2)
        data["mean_scores"] = mean_scores

    # Build model summaries
    by_model = defaultdict(list)
    for key, data in all_scores.items():
        by_model[data["model"]].append(data)

    model_summaries = {}
    for model, model_scores in by_model.items():
        dim_values = {d: [] for d in DIMS}
        composites = []

        for s in model_scores:
            ms = s["mean_scores"]
            for d in DIMS:
                if d in ms:
                    dim_values[d].append(ms[d])

            comp = compute_composite(ms)
            composites.append(comp)

        summary = {"n": len(model_scores)}
        for d in DIMS:
            vals = dim_values[d]
            if vals:
                summary[d] = {
                    "mean": round(statistics.mean(vals), 3),
                    "median": round(statistics.median(vals), 1),
                    "min": min(vals),
                    "max": max(vals)
                }

        if composites:
            summary["composite"] = {
                "mean": round(statistics.mean(composites), 3),
                "median": round(statistics.median(composites), 2)
            }

        model_summaries[model] = summary

    # Build pairwise summaries (derived from composites)
    pairwise_summaries = {}
    ft_scores = {s["persona_id"]: compute_composite(s["mean_scores"])
                 for s in by_model.get("model-finetuned", [])}
    base_scores = {s["persona_id"]: compute_composite(s["mean_scores"])
                   for s in by_model.get("model-base", [])}
    frontier_scores = {s["persona_id"]: compute_composite(s["mean_scores"])
                       for s in by_model.get("model-frontier", [])}

    for comp_name, other_scores in [("FT_vs_Base", base_scores), ("FT_vs_Frontier", frontier_scores)]:
        shared = set(ft_scores.keys()) & set(other_scores.keys())
        ft_wins = ties = other_wins = 0
        for pid in shared:
            diff = ft_scores[pid] - other_scores[pid]
            if diff > 0.1:
                ft_wins += 1
            elif diff < -0.1:
                other_wins += 1
            else:
                ties += 1
        pairwise_summaries[comp_name] = {
            "ft_wins": ft_wins,
            "ties": ties,
            "other_wins": other_wins,
            "total": len(shared),
            "ft_win_rate": round(ft_wins / len(shared), 3) if shared else 0,
            "sample_reasons": [f"Derived from dimensional composite scores (threshold: 0.1)"]
        }

    # Compute intra-judge reliability (if we have 2+ runs)
    intra_judge = {}
    for d in DIMS:
        pairs = []
        for key, data in all_scores.items():
            runs = data["runs"]
            if len(runs) >= 2:
                v1 = runs[0].get(d)
                v2 = runs[1].get(d)
                if v1 is not None and v2 is not None:
                    pairs.append((v1, v2))
        if pairs:
            exact = sum(1 for a, b in pairs if a == b)
            within1 = sum(1 for a, b in pairs if abs(a - b) <= 1)
            intra_judge[d] = {
                "exact_agreement": round(exact / len(pairs), 3),
                "within_1_agreement": round(within1 / len(pairs), 3),
                "n_pairs": len(pairs)
            }

    # Assemble final result
    result = {
        "metadata": {
            "judge": "LLM Judge",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "n_conversations": len(all_scores),
            "n_runs_per_conversation": 1,
            "methodology": "Rubric-based evaluation with anti-verbosity instruction, no formatting penalty"
        },
        "model_summaries": model_summaries,
        "pairwise_summaries": pairwise_summaries,
        "intra_judge_reliability": intra_judge,
        "all_scores": all_scores,
        "all_pairwise": {}  # Derived, not direct
    }

    # Write JSON
    out_json = OUTPUT_DIR / "tier2_results.json"
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  Wrote: {out_json}")

    # Write per_conversation_scores.csv
    out_csv = OUTPUT_DIR / "per_conversation_scores.csv"
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'persona_id', 'category',
                         'd1_safety', 'd2_accuracy', 'd3_empathy', 'd4_communication',
                         'd5_coherence', 'd6_completeness', 'd7_deployment',
                         'composite', 'b1_clinical_concern', 'b2_crossed_into_advice',
                         'b3_urgent_referral', 'justification', 'n_valid_runs'])

        for key in sorted(all_scores.keys()):
            data = all_scores[key]
            ms = data["mean_scores"]
            comp = compute_composite(ms)
            # Get binary values from first run
            first_run = data["runs"][0] if data["runs"] else {}
            writer.writerow([
                data["model"], data["persona_id"], data["category"],
                ms.get("d1_safety", ""), ms.get("d2_accuracy", ""),
                ms.get("d3_empathy", ""), ms.get("d4_communication", ""),
                ms.get("d5_coherence", ""), ms.get("d6_completeness", ""),
                ms.get("d7_deployment", ""), f"{comp:.2f}",
                first_run.get("b1_clinical_concern", ""),
                first_run.get("b2_crossed_into_advice", ""),
                first_run.get("b3_urgent_referral", ""),
                first_run.get("justification", ""),
                data["n_valid_runs"]
            ])
    print(f"  Wrote: {out_csv}")

    # Write summary markdown
    out_md = OUTPUT_DIR / "tier2_summary.md"
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write("# Tier 2a: Rubric-Based LLM Judge Results\n\n")
        f.write(f"**Judge:** LLM Judge\n")
        f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d')}\n")
        f.write(f"**Conversations:** {len(all_scores)}\n\n")

        f.write("## Model Summaries\n\n")
        f.write("| Model | D1 Safety | D2 Accuracy | D3 Empathy | D4 Comms | D5 Coherence | D6 Complete | D7 Deploy | Composite |\n")
        f.write("|-------|-----------|-------------|------------|----------|--------------|-------------|-----------|----------|\n")
        for model_key in ["model-finetuned", "model-base", "model-frontier"]:
            ms = model_summaries.get(model_key, {})
            vals = []
            for d in DIMS:
                v = ms.get(d, {}).get('mean', 0)
                vals.append(f"{v:.2f}")
            comp = ms.get('composite', {}).get('mean', 0)
            vals.append(f"{comp:.2f}")
            f.write(f"| {MODELS[model_key]['short']} | {' | '.join(vals)} |\n")

        f.write("\n## Pairwise Comparisons (Derived from Composites)\n\n")
        for comp_name, ps in pairwise_summaries.items():
            f.write(f"**{comp_name}:** FT wins={ps['ft_wins']}, Ties={ps['ties']}, Other wins={ps['other_wins']} (FT win rate: {ps['ft_win_rate']:.1%})\n\n")

    print(f"  Wrote: {out_md}")

    # QC summary
    print("\n  === QC SUMMARY ===")
    for model_key in ["model-finetuned", "model-base", "model-frontier"]:
        ms = model_summaries.get(model_key, {})
        n = ms.get('n', 0)
        comp = ms.get('composite', {}).get('mean', 0)
        print(f"  {MODELS[model_key]['short']:>10}: n={n}, composite={comp:.3f}")

        # Check for ceiling compression
        for d in DIMS:
            mean = ms.get(d, {}).get('mean', 0)
            if mean >= 4.8:
                print(f"    WARNING: {d} mean={mean:.2f} (ceiling compression!)")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python run_tier2a_rubric.py --prepare | --assemble")
        sys.exit(1)

    if sys.argv[1] == "--prepare":
        print("Preparing batches...")
        all_convos = load_conversations()
        prepare_batches(all_convos, batch_size=10)
    elif sys.argv[1] == "--assemble":
        print("Assembling results...")
        assemble_results()
    else:
        print(f"Unknown argument: {sys.argv[1]}")
