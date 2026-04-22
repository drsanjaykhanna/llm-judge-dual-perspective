"""
Naturalness scoring for detecting synthetic conversation patterns.

Implements EVAL-04 specification: detect and flag "too clean" synthetic patterns.
"""

import re
import json
from typing import List, Dict, Optional
from dataclasses import dataclass, field


@dataclass
class NaturalnessIssue:
    """A detected naturalness issue in a conversation."""
    issue_type: str
    description: str
    severity: str  # "warning" | "error"
    location: Optional[str] = None
    matched_text: Optional[str] = None


@dataclass
class NaturalnessReport:
    """Report for a single conversation's naturalness."""
    conversation_id: str
    score: float  # 0-1, higher is more natural
    issues: List[NaturalnessIssue]
    passed: bool  # True if score >= threshold


@dataclass
class DatasetNaturalnessReport:
    """Aggregate naturalness report for dataset."""
    total_conversations: int
    pass_rate: float
    passed_count: int
    failed_count: int
    common_issues: Dict[str, int]
    flagged_conversations: List[str]
    recommendations: List[str] = field(default_factory=list)


class NaturalnessScorer:
    """
    Scorer for detecting synthetic conversation patterns.
    
    Detects:
    - Overly formal language inconsistent with casual speech
    - Repetitive phrase structures
    - Perfect grammar that seems unnatural
    - Generic LLM-style responses
    - Missing conversational markers (um, uh, well, etc.)
    - Unnaturally consistent turn lengths
    """
    
    # Synthetic patterns to detect (regex, case-insensitive)
    SYNTHETIC_PATTERNS = {
        "generic_opener": {
            "patterns": [
                r"(?i)^(hello|hi)[,!.]?\s+(my name is|I am|I'm)\s+\w+",
                r"(?i)^thank you for (calling|contacting|reaching out)",
                r"(?i)^(certainly|absolutely|of course)[,!]?\s+(I'd be|I would be)",
            ],
            "description": "Generic LLM-style opener",
            "severity": "warning"
        },
        "bullet_point_speech": {
            "patterns": [
                r"(?i)(firstly|secondly|thirdly|finally|in conclusion)",
                r"(?i)(there are (three|four|five) (main|key) (points|reasons|things))",
                r"(?i)(let me (outline|list|summarize))",
            ],
            "description": "Bullet-point style speech (unnatural for conversation)",
            "severity": "error"
        },
        "excessive_hedging": {
            "patterns": [
                r"(?i)(I understand your concern[s]?\.?\s+){2,}",
                r"(?i)(that's a (great|good|valid) (question|point)\.?\s+){2,}",
                r"(?i)(I hear you\.?\s+){2,}",
            ],
            "description": "Excessive hedging phrases (LLM pattern)",
            "severity": "warning"
        },
        "formal_transition": {
            "patterns": [
                r"(?i)(furthermore|moreover|additionally|in addition)[,]?\s+",
                r"(?i)(it is (important|crucial|essential) to (note|understand|recognize))",
                r"(?i)(having said that|with that (being|in mind))",
            ],
            "description": "Overly formal transition phrase",
            "severity": "warning"
        },
        "robotic_acknowledgment": {
            "patterns": [
                r"(?i)^(I understand\.)\s*(I understand\.)",
                r"(?i)(thank you for sharing that\.?\s+){2,}",
                r"(?i)^(yes,?\s+){3,}",
            ],
            "description": "Robotic repetitive acknowledgment",
            "severity": "error"
        },
        "perfect_enumeration": {
            "patterns": [
                r"(?i)(1\)|a\)|first:).*?(2\)|b\)|second:).*?(3\)|c\)|third:)",
            ],
            "description": "Perfect enumeration (unnatural in speech)",
            "severity": "error"
        },
        "no_contractions": {
            "patterns": [
                r"\b(I am|you are|we are|they are|it is|that is|what is|there is)\b",
                r"\b(do not|does not|did not|will not|would not|could not|should not)\b",
                r"\b(cannot|I have|you have|we have|they have)\b",
            ],
            "description": "Missing contractions (overly formal)",
            "severity": "warning",
            "threshold": 5  # Only flag if multiple occurrences
        },
    }
    
    # Conversational markers that indicate natural speech
    NATURAL_MARKERS = [
        r"\b(um+|uh+|er+|hmm+)\b",
        r"\b(well|so|anyway|you know|I mean|like)\b",
        r"\b(right|okay|yeah|yep|nope|dunno)\b",
        r"\.{3}",  # Ellipsis (trailing off)
        r" - ",  # Em-dash interruption
    ]
    
    def __init__(self, threshold: float = 0.7):
        """
        Initialize the scorer.
        
        Args:
            threshold: Minimum score to pass (0-1)
        """
        self.threshold = threshold
        
        # Compile patterns
        self.compiled_patterns = {}
        for name, config in self.SYNTHETIC_PATTERNS.items():
            self.compiled_patterns[name] = {
                "patterns": [re.compile(p) for p in config["patterns"]],
                "description": config["description"],
                "severity": config["severity"],
                "threshold": config.get("threshold", 1)
            }
        
        self.natural_patterns = [re.compile(p, re.IGNORECASE) for p in self.NATURAL_MARKERS]
    
    def detect_issues(self, text: str) -> List[NaturalnessIssue]:
        """Detect naturalness issues in text."""
        issues = []
        
        for name, config in self.compiled_patterns.items():
            match_count = 0
            matched_texts = []
            
            for pattern in config["patterns"]:
                matches = pattern.findall(text)
                if matches:
                    match_count += len(matches) if isinstance(matches[0], str) else len(matches)
                    for m in matches:
                        matched_texts.append(m if isinstance(m, str) else m[0])
            
            if match_count >= config["threshold"]:
                issues.append(NaturalnessIssue(
                    issue_type=name,
                    description=config["description"],
                    severity=config["severity"],
                    matched_text=matched_texts[0] if matched_texts else None
                ))
        
        return issues
    
    def count_natural_markers(self, text: str) -> int:
        """Count natural conversational markers in text."""
        count = 0
        for pattern in self.natural_patterns:
            count += len(pattern.findall(text))
        return count
    
    def analyze_turn_lengths(self, turns: List[Dict]) -> Optional[NaturalnessIssue]:
        """Check if turn lengths are unnaturally consistent."""
        if len(turns) < 4:
            return None
        
        # Get patient turn lengths
        patient_lengths = [
            len(t.get("content", "").split()) 
            for t in turns 
            if t.get("role") == "patient"
        ]
        
        if len(patient_lengths) < 3:
            return None
        
        # Calculate variance
        mean_len = sum(patient_lengths) / len(patient_lengths)
        variance = sum((l - mean_len) ** 2 for l in patient_lengths) / len(patient_lengths)
        
        # Very low variance indicates robotic consistency
        if variance < 5 and mean_len > 10:
            return NaturalnessIssue(
                issue_type="consistent_length",
                description="Unnaturally consistent turn lengths",
                severity="warning",
                matched_text=f"variance={variance:.2f}, mean={mean_len:.1f}"
            )
        
        return None
    
    def score_conversation(self, conversation: Dict) -> NaturalnessReport:
        """
        Score a single conversation for naturalness.
        
        Returns:
            NaturalnessReport with score and issues
        """
        conv_id = conversation.get("conversation_id", "unknown")
        turns = conversation.get("turns", [])
        
        # Combine all text for analysis
        full_text = " ".join(t.get("content", "") for t in turns)
        patient_text = " ".join(
            t.get("content", "") for t in turns if t.get("role") == "patient"
        )
        agent_text = " ".join(
            t.get("content", "") for t in turns if t.get("role") == "agent"
        )
        
        issues = []
        
        # Check for synthetic patterns in full conversation
        issues.extend(self.detect_issues(full_text))
        
        # Check agent-specific issues
        agent_issues = self.detect_issues(agent_text)
        for issue in agent_issues:
            issue.location = "agent"
        issues.extend(agent_issues)
        
        # Check patient-specific issues
        patient_issues = self.detect_issues(patient_text)
        for issue in patient_issues:
            issue.location = "patient"
        issues.extend(patient_issues)
        
        # Check turn length consistency
        length_issue = self.analyze_turn_lengths(turns)
        if length_issue:
            issues.append(length_issue)
        
        # Count natural markers (bonus points)
        natural_count = self.count_natural_markers(patient_text)
        
        # Calculate score
        # Start at 1.0, deduct for issues
        score = 1.0
        for issue in issues:
            if issue.severity == "error":
                score -= 0.3
            elif issue.severity == "warning":
                score -= 0.1
        
        # Bonus for natural markers (max +0.2)
        score += min(0.2, natural_count * 0.02)
        
        # Clamp to 0-1
        score = max(0.0, min(1.0, score))
        
        # Deduplicate issues by type
        seen_types = set()
        unique_issues = []
        for issue in issues:
            if issue.issue_type not in seen_types:
                unique_issues.append(issue)
                seen_types.add(issue.issue_type)
        
        passed = score >= self.threshold
        
        return NaturalnessReport(
            conversation_id=conv_id,
            score=score,
            issues=unique_issues,
            passed=passed
        )
    
    def analyze_dataset(self, conversations: List[Dict]) -> DatasetNaturalnessReport:
        """
        Analyze naturalness across entire dataset.
        
        Returns:
            DatasetNaturalnessReport with aggregate metrics
        """
        reports = [self.score_conversation(c) for c in conversations]
        
        passed_count = sum(1 for r in reports if r.passed)
        failed_count = len(reports) - passed_count
        
        # Count common issues
        issue_counts = {}
        for report in reports:
            for issue in report.issues:
                issue_counts[issue.issue_type] = issue_counts.get(issue.issue_type, 0) + 1
        
        # Get flagged conversation IDs
        flagged = [r.conversation_id for r in reports if not r.passed]
        
        # Generate recommendations
        recommendations = []
        for issue_type, count in sorted(issue_counts.items(), key=lambda x: -x[1]):
            if count > len(conversations) * 0.1:  # More than 10% affected
                config = self.SYNTHETIC_PATTERNS.get(issue_type, {})
                recommendations.append(
                    f"'{config.get('description', issue_type)}' detected in {count} conversations. "
                    f"Review generation prompts."
                )
        
        if not recommendations:
            recommendations.append("Naturalness scores within acceptable ranges.")
        
        pass_rate = passed_count / len(reports) if reports else 0
        
        return DatasetNaturalnessReport(
            total_conversations=len(conversations),
            pass_rate=pass_rate,
            passed_count=passed_count,
            failed_count=failed_count,
            common_issues=issue_counts,
            flagged_conversations=flagged,
            recommendations=recommendations
        )


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python naturalness_scorer.py <conversations.jsonl>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    conversations = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                conversations.append(json.loads(line))
    
    scorer = NaturalnessScorer()
    report = scorer.analyze_dataset(conversations)
    
    print(f"\n=== Naturalness Report ===")
    print(f"Total: {report.total_conversations}")
    print(f"Passed: {report.passed_count} ({report.pass_rate:.1%})")
    print(f"Failed: {report.failed_count}")
    
    print(f"\n=== Common Issues ===")
    for issue, count in sorted(report.common_issues.items(), key=lambda x: -x[1]):
        print(f"  {issue}: {count}")
    
    print(f"\n=== Recommendations ===")
    for rec in report.recommendations:
        print(f"  - {rec}")
    
    if report.flagged_conversations:
        print(f"\n=== Flagged Conversations (first 10) ===")
        for conv_id in report.flagged_conversations[:10]:
            print(f"  - {conv_id}")
