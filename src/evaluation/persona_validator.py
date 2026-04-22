"""
Persona Consistency Validator

Validates that patient turns maintain assigned persona characteristics
throughout conversations. Based on Phase 01 persona signal research.
"""

import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from collections import Counter


@dataclass
class PersonaSignalMatch:
    """A detected persona signal in text."""
    persona: str
    signal_type: str
    matched_text: str
    confidence: float


@dataclass
class ConsistencyReport:
    """Report for a single conversation's persona consistency."""
    conversation_id: str
    assigned_persona: str
    detected_signals: List[PersonaSignalMatch]
    primary_detected: str
    consistency_score: float
    passed: bool
    notes: List[str] = field(default_factory=list)


@dataclass
class DatasetConsistencyReport:
    """Aggregate consistency report for dataset."""
    total_conversations: int
    pass_rate: float
    passed_count: int
    failed_count: int
    per_persona: Dict[str, Dict]
    confusion_matrix: Dict[str, Dict[str, int]]
    flagged_conversations: List[str]
    recommendations: List[str]


class PersonaValidator:
    """
    Validates persona consistency in conversations.
    
    Persona types (from Phase 01 research):
    - F: Fatalistic - "damage already done", "what's the point", "too late"
    - S: Stigmatized - "my own fault", "embarrassed", "don't want lecture"
    - A: Anxious - "worried", "frightening", "death sentence", "scared"
    - L: Low Health Literacy - "simple words", "don't understand", "daughter help"
    - N: Non-engaged - "not interested", "busy", "lot of bother", "no time"
    - X: Neutral - Information-seeking, practical questions
    """
    
    # Persona signal patterns (regex, case-insensitive)
    PERSONA_SIGNALS = {
        "F": {  # Fatalistic
            "core": [
                r"(?i)\b(damage\s+is\s+(already\s+)?done|damage's\s+done)\b",
                r"(?i)\b(what'?s?\s+the\s+point|too\s+late\s+for\s+me)\b",
                r"(?i)\b(going\s+to\s+get\s+it\s+anyway|if\s+i'?m?\s+going\s+to\s+get\s+it)\b",
                r"(?i)\b(bit\s+late|probably\s+too\s+late)\b",
            ],
            "supporting": [
                r"(?i)\b(smoked\s+for\s+(decades|years|about\s+\d+\s+years))\b",
                r"(?i)\b(won'?t\s+change\s+anything)\b",
                r"(?i)\b(at\s+my\s+age)\b",
            ]
        },
        "S": {  # Stigmatized
            "core": [
                r"(?i)\b(my\s+own\s+fault|it'?s?\s+my\s+fault)\b",
                r"(?i)\b(embarrassed|ashamed)\b",
                r"(?i)\b(don'?t\s+want\s+a?\s*lecture|no\s+lectures?)\b",
                r"(?i)\b(judge\s+me|judging\s+me|be\s+judged)\b",
            ],
            "supporting": [
                r"(?i)\b(made\s+me\s+feel\s+(bad|awful|guilty))\b",
                r"(?i)\b(non[\-\s]?judgemental|kind\s+staff)\b",
                r"(?i)\b(confidential)\b",
            ]
        },
        "A": {  # Anxious
            "core": [
                r"(?i)\b(really\s+worried|I'?m?\s+worried|bit\s+worried)\b",
                r"(?i)\b(frightening|frightened|scared)\b",
                r"(?i)\b(death\s+sentence|terrible|awful)\b",
                r"(?i)\b(anxious|nervous|dreading)\b",
            ],
            "supporting": [
                r"(?i)\b(what\s+if\s+they\s+find)\b",
                r"(?i)\b(waiting\s+sounds?\s+awful)\b",
                r"(?i)\b(claustrophobic|enclosed)\b",
                r"(?i)\b(mean\s+I'?m?\s+(already\s+)?(sick|ill))\b",
            ]
        },
        "L": {  # Low Health Literacy
            "core": [
                r"(?i)\b(simple\s+words?|plain\s+words?)\b",
                r"(?i)\b(don'?t\s+(really\s+)?understand|didn'?t\s+understand)\b",
                r"(?i)\b(big\s+(medical\s+)?words?)\b",
                r"(?i)\b((my\s+)?daughter\s+(help|come|with\s+me))\b",
            ],
            "supporting": [
                r"(?i)\b(explain\s+(it\s+)?in\s+simple)\b",
                r"(?i)\b(step[\-\s]by[\-\s]step)\b",
                r"(?i)\b(don'?t\s+want\s+(any\s+more\s+)?letters?)\b",
            ]
        },
        "N": {  # Non-engaged
            "core": [
                r"(?i)\b(not\s+(really\s+)?interested)\b",
                r"(?i)\b(lot\s+of\s+bother|too\s+much\s+bother)\b",
                r"(?i)\b(haven'?t\s+got\s+the?\s+time|no\s+time|bit\s+busy)\b",
                r"(?i)\b(think\s+about\s+it|let\s+you\s+know)\b",
            ],
            "supporting": [
                r"(?i)\b(not\s+keen)\b",
                r"(?i)\b(faff|faffing|palaver)\b",
                r"(?i)\b(quick(er|ly)?\s+way|easier\s+way)\b",
            ]
        },
        "X": {  # Neutral/Information-seeking
            "core": [
                r"(?i)\b(what\s+happens\s+at|what\s+actually\s+happens)\b",
                r"(?i)\b(how\s+long\s+(does|will|would)\s+(it|the))\b",
                r"(?i)\b(where\s+(do\s+)?I\s+(need\s+to\s+)?go)\b",
                r"(?i)\b(can\s+I\s+bring|will\s+it\s+cost)\b",
            ],
            "supporting": [
                r"(?i)\b(tell\s+me\s+(more\s+)?about)\b",
                r"(?i)\b(what\s+do\s+I\s+need\s+to\s+bring)\b",
                r"(?i)\b(book\s+(an?\s+)?appointment)\b",
            ]
        }
    }
    
    def __init__(self, consistency_threshold: float = 0.5):
        """
        Initialize validator.
        
        Args:
            consistency_threshold: Minimum score to pass (0-1)
        """
        self.consistency_threshold = consistency_threshold
        
        # Compile patterns
        self.compiled_patterns = {}
        for persona, categories in self.PERSONA_SIGNALS.items():
            self.compiled_patterns[persona] = {
                "core": [re.compile(p) for p in categories["core"]],
                "supporting": [re.compile(p) for p in categories["supporting"]]
            }
    
    def extract_patient_text(self, conversation: Dict) -> str:
        """Extract all patient turns as single text."""
        turns = conversation.get("turns", [])
        patient_texts = [t["content"] for t in turns if t.get("role") == "patient"]
        return " ".join(patient_texts)
    
    def detect_signals(self, text: str) -> List[PersonaSignalMatch]:
        """Detect persona signals in text."""
        signals = []
        
        for persona, categories in self.compiled_patterns.items():
            # Core signals (higher weight)
            for pattern in categories["core"]:
                for match in pattern.finditer(text):
                    signals.append(PersonaSignalMatch(
                        persona=persona,
                        signal_type="core",
                        matched_text=match.group(),
                        confidence=0.8
                    ))
            
            # Supporting signals (lower weight)
            for pattern in categories["supporting"]:
                for match in pattern.finditer(text):
                    signals.append(PersonaSignalMatch(
                        persona=persona,
                        signal_type="supporting",
                        matched_text=match.group(),
                        confidence=0.4
                    ))
        
        return signals
    
    def calculate_consistency(self, assigned: str, signals: List[PersonaSignalMatch]) -> Tuple[float, str]:
        """
        Calculate consistency score between assigned persona and detected signals.
        
        Returns:
            Tuple of (score, primary_detected_persona)
        """
        if not signals:
            # No signals detected - for X (neutral), this is expected
            if assigned == "X":
                return 0.7, "X"
            return 0.3, "unknown"
        
        # Count weighted signals per persona
        persona_scores = Counter()
        for signal in signals:
            weight = signal.confidence
            persona_scores[signal.persona] += weight
        
        # Get primary detected persona
        primary_detected = persona_scores.most_common(1)[0][0] if persona_scores else "unknown"
        
        # Calculate consistency score
        total_weight = sum(persona_scores.values())
        assigned_weight = persona_scores.get(assigned, 0)
        
        if total_weight == 0:
            return 0.5, primary_detected
        
        # Base consistency from assigned persona signals
        consistency = assigned_weight / total_weight
        
        # Bonus for strong core signal detection
        core_assigned = sum(
            s.confidence for s in signals 
            if s.persona == assigned and s.signal_type == "core"
        )
        if core_assigned > 0:
            consistency = min(1.0, consistency + 0.2)
        
        return consistency, primary_detected
    
    def validate_conversation(self, conversation: Dict) -> ConsistencyReport:
        """Validate persona consistency for a single conversation."""
        conv_id = conversation.get("conversation_id", "unknown")
        assigned = conversation.get("persona", "X")
        
        # Extract and analyze patient text
        patient_text = self.extract_patient_text(conversation)
        signals = self.detect_signals(patient_text)
        
        # Calculate consistency
        score, primary = self.calculate_consistency(assigned, signals)
        passed = score >= self.consistency_threshold
        
        # Generate notes
        notes = []
        if not passed:
            notes.append(f"Assigned {assigned} but primarily detected {primary}")
        if signals and primary != assigned:
            notes.append(f"Detected {len([s for s in signals if s.persona == primary])} signals for {primary}")
        
        return ConsistencyReport(
            conversation_id=conv_id,
            assigned_persona=assigned,
            detected_signals=signals,
            primary_detected=primary,
            consistency_score=score,
            passed=passed,
            notes=notes
        )
    
    def validate_dataset(self, conversations: List[Dict]) -> DatasetConsistencyReport:
        """Validate persona consistency across dataset."""
        reports = [self.validate_conversation(c) for c in conversations]
        
        passed_count = sum(1 for r in reports if r.passed)
        failed_count = len(reports) - passed_count
        
        # Per-persona stats
        per_persona = {}
        for persona in self.PERSONA_SIGNALS.keys():
            persona_reports = [r for r in reports if r.assigned_persona == persona]
            if persona_reports:
                per_persona[persona] = {
                    "count": len(persona_reports),
                    "pass_rate": sum(1 for r in persona_reports if r.passed) / len(persona_reports),
                    "avg_score": sum(r.consistency_score for r in persona_reports) / len(persona_reports)
                }
        
        # Build confusion matrix
        confusion = {p: Counter() for p in self.PERSONA_SIGNALS.keys()}
        for report in reports:
            confusion[report.assigned_persona][report.primary_detected] += 1
        
        # Flagged conversations
        flagged = [r.conversation_id for r in reports if not r.passed]
        
        # Recommendations
        recommendations = []
        for persona, stats in per_persona.items():
            if stats["pass_rate"] < 0.8:
                recommendations.append(
                    f"Persona {persona} has low consistency ({stats['pass_rate']:.0%}). "
                    f"Review prompts and signal patterns."
                )
        
        if not recommendations:
            recommendations.append("Persona consistency within acceptable ranges.")
        
        return DatasetConsistencyReport(
            total_conversations=len(conversations),
            pass_rate=passed_count / len(conversations) if conversations else 0,
            passed_count=passed_count,
            failed_count=failed_count,
            per_persona=per_persona,
            confusion_matrix={k: dict(v) for k, v in confusion.items()},
            flagged_conversations=flagged,
            recommendations=recommendations
        )


if __name__ == "__main__":
    import sys
    import json
    
    if len(sys.argv) < 2:
        print("Usage: python persona_validator.py <conversations.jsonl>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    conversations = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                conversations.append(json.loads(line))
    
    validator = PersonaValidator()
    report = validator.validate_dataset(conversations)
    
    print(f"\n=== Persona Consistency Report ===")
    print(f"Total: {report.total_conversations}")
    print(f"Pass rate: {report.pass_rate:.1%} (target: >90%)")
    print(f"Passed: {report.passed_count}, Failed: {report.failed_count}")
    
    print(f"\n=== Per-Persona Stats ===")
    for persona, stats in sorted(report.per_persona.items()):
        print(f"  {persona}: n={stats['count']}, pass_rate={stats['pass_rate']:.1%}, avg_score={stats['avg_score']:.2f}")
    
    print(f"\n=== Confusion Matrix ===")
    print("Assigned → Detected")
    for assigned, detected in sorted(report.confusion_matrix.items()):
        if detected:
            det_str = ", ".join(f"{k}:{v}" for k, v in sorted(detected.items()))
            print(f"  {assigned}: {det_str}")
