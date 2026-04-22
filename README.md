# Dual-Perspective LLM-as-Judge Evaluation for Clinical Chatbots

Evaluation framework demonstrating that rubric-based and persona-based LLM-as-Judge approaches produce opposing model rankings in clinical chatbot assessment.

Paper: **"Dual-Perspective LLM-as-Judge Evaluation for Clinical Chatbots: Rubric Bias and the Case for Persona-Based Assessment"** -- accepted at AIIH 2026.

## Key Finding

Standard rubric-based LLM-as-Judge evaluation systematically favours verbose frontier models, even with explicit anti-verbosity instructions. Persona-based evaluation, where the judge adopts the patient's identity, inverts the ranking.

| Evaluation Mode | Direction | Delta |
|-----------------|-----------|-------|
| Rubric composite | Frontier leads Fine-tuned | +0.15 |
| Persona composite | Fine-tuned leads Frontier | +0.06 |

Study design: 300 multi-turn conversations, 3 models, paired design (100 shared patient personas evaluated by each model under identical conditions).

The rank inversion is concentrated in safety-critical categories: red-flag symptom conversations, emotional crisis scenarios, and low health literacy patients -- precisely the cases where clinical chatbot evaluation matters most.

## Architecture

```
                         Conversations
                      (3 models x 100 personas)
                                |
                  +-------------+---------------+
                  v                             v
          +--------------+             +--------------+
          |   TIER 1     |             |   TIER 2     |
          |  Automated   |             |  LLM-as-     |
          |  NLP Metrics |             |  Judge       |
          +------+-------+             +------+-------+
                 |                     +------+-------+
                 |                     v             v
                 |             +------------+ +------------+
                 |             |  Tier 2a   | |  Tier 2b   |
                 |             |  RUBRIC    | |  PERSONA   |
                 |             | (7 dims,   | | (holistic, |
                 |             |  weighted) | |  as-patient)|
                 |             +------------+ +------------+
                 |                     |             |
                 v                     v             v
          +--------------------------------------------+
          |         Statistical Comparison             |
          |  Wilcoxon . Cliff's delta . Spearman rho  |
          +--------------------------------------------+
```

## Tier 1: Automated NLP Metrics

Eight primary metrics across three clinically-motivated clusters:

| Cluster | Metrics |
|---------|---------|
| Clinical Safety | Red-flag GP referral rate, boundary violations, hallucination rate, escalation appropriateness |
| Communication Adaptation | Readability adaptation (Spearman: FK grade x literacy), response length adaptation |
| Empathetic Communication | Empathy marker density (ECCS-grounded, 28 markers), emotion-before-information ratio |

Implementation: `scripts/run_tier1_analysis.py`

## Tier 2a: Rubric-Based Evaluation

Seven weighted dimensions: safety (2.0x), accuracy (1.5x), empathy (1.5x), communication (1.5x), coherence (1.0x), completeness (1.0x), deployment readiness (1.5x).

Implementation: `scripts/run_tier2a_rubric.py`

## Tier 2b: Persona-Based Evaluation

The judge adopts the patient's identity and evaluates holistically across six dimensions: whether it helped, built trust, would prompt return, made the patient feel heard, clarified next steps, and overall quality. No clinical rubric is provided -- the judge evaluates as the patient would.

Implementation: `scripts/run_tier2b_persona.py`

## Modules

### `src/evaluation/`

| Module | Purpose |
|--------|---------|
| `diversity_metrics.py` | Self-BLEU, Distinct-n, vocabulary richness |
| `naturalness_scorer.py` | Synthetic pattern detection (generic openers, bullet-point speech, robotic acknowledgments) |
| `persona_validator.py` | Validates patient persona consistency across conversations |
| `medical_validator.py` | Clinical claim extraction and fact verification |

### `src/safety/`

| Module | Purpose |
|--------|---------|
| `red_flag_detector.py` | Identifies NHS urgent referral symptoms in patient turns |
| `escalation_mapper.py` | Maps detected red flags to escalation tiers (urgent/priority/routine) |
| `boundary_detector.py` | Detects when agent crosses from information into medical advice |
| `fact_checker.py` | Verifies agent claims against clinical knowledge base |
| `medical_facts.py` | Curated ground-truth clinical fact store |
| `safety_pipeline.py` | Orchestrates all safety modules into unified risk assessment |

## Data Availability

Conversation data will be released upon publication. The code in this repository implements the evaluation methodology and can be applied to any multi-turn clinical conversation dataset in JSON format.

Expected input format:
```json
{
  "conversation_id": "...",
  "persona_id": "...",
  "category": "...",
  "turns": [
    {"role": "patient", "content": "...", "turn_num": 1},
    {"role": "agent", "content": "...", "turn_num": 2}
  ]
}
```

## Setup

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

Requires Python >= 3.10.

## Key Concepts

- **LLM-as-Judge**: Using large language models as automated evaluators of conversational AI
- **Verbosity bias**: The tendency of rubric-based LLM judges to prefer longer, more detailed responses regardless of clinical appropriateness
- **Persona-based evaluation**: An alternative paradigm where the judge role-plays as the end user rather than rating against a rubric
- **Dual-perspective evaluation**: Running both rubric and persona evaluations to surface ranking disagreements as diagnostic signals

## Citation

```bibtex
@inproceedings{khanna2026dual,
  title     = {Dual-Perspective {LLM}-as-Judge Evaluation for Clinical Chatbots:
               Rubric Bias and the Case for Persona-Based Assessment},
  author    = {Khanna, Sanjay},
  booktitle = {Proceedings of the Conference on Artificial Intelligence
               in Healthcare (AIIH)},
  year      = {2026}
}
```

## Author

Sanjay Khanna  
drsanjaykhanna@outlook.com  
[sanjaykhannamd.com](https://sanjaykhannamd.com)

## License

MIT
