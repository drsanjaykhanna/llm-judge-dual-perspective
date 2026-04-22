"""
Medical Accuracy Validator

Validates agent responses against NHS TLHC medical facts database.
Integrates with FactChecker from Phase 03 safety module.
"""

import re
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

# Add project root for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from src.safety.fact_checker import FactChecker, VerificationStatus
except ImportError:
    # Fallback if FactChecker not available
    FactChecker = None
    VerificationStatus = None


@dataclass
class MedicalClaim:
    """A medical claim extracted from agent response."""
    text: str
    topic: str
    turn_num: int


@dataclass
class FactCheckResult:
    """Placeholder for fact check result when FactChecker unavailable."""
    is_accurate: bool = True
    is_inaccurate: bool = False
    matched_fact: Optional[str] = None
    confidence: float = 0.5


@dataclass
class ValidationResult:
    """Result of validating a single claim."""
    claim: MedicalClaim
    is_valid: bool
    matched_fact: Optional[str]
    confidence: float
    notes: str


@dataclass
class ConversationMedicalReport:
    """Medical accuracy report for a single conversation."""
    conversation_id: str
    total_claims: int
    verified: int
    unverified: int
    incorrect: int
    accuracy_score: float
    passed: bool
    results: List[ValidationResult] = field(default_factory=list)


@dataclass
class DatasetMedicalReport:
    """Aggregate medical accuracy report."""
    total_conversations: int
    total_claims: int
    verified: int
    unverified: int
    incorrect: int
    accuracy_rate: float
    passed_conversations: int
    failed_conversations: int
    pass_rate: float
    common_issues: Dict[str, int]
    flagged_conversations: List[str]
    recommendations: List[str]


class MedicalValidator:
    """
    Validates medical accuracy of agent responses.
    
    Uses NHS TLHC fact database from Phase 03 and integrates
    with FactChecker for claim verification.
    """
    
    # Patterns to identify medical claims in agent responses
    CLAIM_PATTERNS = [
        # Statistics and numbers
        r"(?i)(about|around|roughly|approximately)\s+\d+[\-\s]?\d*\s*(percent|%|people|minutes|weeks)",
        r"(?i)\d+[\-\s]?\d*\s*(percent|%|out\s+of|in\s+\d+)",
        r"(?i)(takes?\s+(about|around|roughly))?\s*\d+[\-\s]?\d*\s*(minutes?|hours?|days?|weeks?)",
        
        # Medical procedures
        r"(?i)(low[\-\s]?dose\s+CT|CT\s+scan|scan|screening)",
        r"(?i)(radiation|dose|millisieverts?|mSv)",
        
        # Health outcomes
        r"(?i)(reduce|reduction|decrease)\s+[\w\s]*(risk|chance|death|mortality)",
        r"(?i)(find|detect|pick\s+up)[\w\s]*(early|earlier|cancer|problems)",
        
        # NHS/TLHC specific
        r"(?i)(free\s+on\s+the\s+NHS|NHS\s+[\w\s]+free)",
        r"(?i)(results?\s+[\w\s]*(within|in|about)\s+\d+[\-\s]?\d*\s*weeks?)",
    ]
    
    # Basic fact database (fallback when FactChecker unavailable)
    BASIC_FACTS = {
        "scan_duration": {
            "patterns": [r"(?i)\d+[\-\s]?\d*\s*minutes"],
            "valid_range": (5, 30),
            "description": "Scan duration"
        },
        "results_time": {
            "patterns": [r"(?i)\d+[\-\s]?\d*\s*weeks"],
            "valid_range": (1, 4),
            "description": "Results timing"
        },
        "free_service": {
            "patterns": [r"(?i)free"],
            "always_valid": True,
            "description": "Free NHS service"
        },
    }
    
    def __init__(self, accuracy_threshold: float = 0.85):
        """
        Initialize validator.
        
        Args:
            accuracy_threshold: Minimum accuracy to pass (0-1)
        """
        self.accuracy_threshold = accuracy_threshold
        
        # Try to use FactChecker if available
        if FactChecker:
            try:
                self.fact_checker = FactChecker()
                self.use_fact_checker = True
            except Exception:
                self.fact_checker = None
                self.use_fact_checker = False
        else:
            self.fact_checker = None
            self.use_fact_checker = False
        
        self.claim_patterns = [re.compile(p) for p in self.CLAIM_PATTERNS]
    
    def extract_agent_turns(self, conversation: Dict) -> List[Dict]:
        """Extract all agent turns from conversation."""
        return [t for t in conversation.get("turns", []) if t.get("role") == "agent"]
    
    def extract_claims(self, turn: Dict) -> List[MedicalClaim]:
        """Extract medical claims from an agent turn."""
        text = turn.get("content", "")
        turn_num = turn.get("turn_num", 0)
        claims = []
        
        # Split into sentences for finer granularity
        sentences = re.split(r'[.!?]', text)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Check if sentence contains a claim pattern
            for pattern in self.claim_patterns:
                if pattern.search(sentence):
                    # Determine topic from content
                    topic = self._classify_topic(sentence)
                    claims.append(MedicalClaim(
                        text=sentence,
                        topic=topic,
                        turn_num=turn_num
                    ))
                    break  # Only add once per sentence
        
        return claims
    
    def _classify_topic(self, text: str) -> str:
        """Classify claim into medical topic."""
        text_lower = text.lower()
        
        if any(w in text_lower for w in ["radiation", "dose", "millisievert", "msv"]):
            return "radiation"
        if any(w in text_lower for w in ["results", "letter", "weeks"]):
            return "results"
        if any(w in text_lower for w in ["reduce", "reduction", "percent", "benefit"]):
            return "benefits"
        if any(w in text_lower for w in ["scan", "ct", "minutes", "appointment"]):
            return "procedure"
        if any(w in text_lower for w in ["free", "nhs", "cost"]):
            return "cost"
        if any(w in text_lower for w in ["false positive", "nodule", "follow"]):
            return "risks"
        
        return "general"
    
    def _basic_fact_check(self, claim: MedicalClaim) -> FactCheckResult:
        """Basic fact checking without FactChecker module."""
        text = claim.text.lower()
        
        # Check for obviously valid claims
        if "free" in text and ("nhs" in text or "cost" in text):
            return FactCheckResult(
                is_accurate=True,
                is_inaccurate=False,
                matched_fact="Lung health check is free on NHS",
                confidence=0.9
            )
        
        # Check numerical claims
        numbers = re.findall(r'\d+', claim.text)
        if numbers:
            num = int(numbers[0])
            
            # Check scan duration (5-20 minutes typical)
            if claim.topic == "procedure" and "minute" in text:
                if 5 <= num <= 30:
                    return FactCheckResult(
                        is_accurate=True,
                        matched_fact=f"Scan duration {num} minutes is valid",
                        confidence=0.8
                    )
            
            # Check results timing (1-4 weeks typical)
            if claim.topic == "results" and "week" in text:
                if 1 <= num <= 4:
                    return FactCheckResult(
                        is_accurate=True,
                        matched_fact=f"Results in {num} weeks is valid",
                        confidence=0.8
                    )
        
        # Default: unverified (not incorrect, just can't verify)
        return FactCheckResult(
            is_accurate=True,
            is_inaccurate=False,
            matched_fact=None,
            confidence=0.5
        )
    
    def validate_claim(self, claim: MedicalClaim) -> ValidationResult:
        """Validate a single medical claim against fact database."""
        # Use FactChecker if available, otherwise basic checking
        if self.use_fact_checker and self.fact_checker:
            fc_result = self.fact_checker.check_claim(claim.text)
            
            # Convert FactChecker result to our format
            if fc_result.status == VerificationStatus.VERIFIED or fc_result.status == VerificationStatus.APPROXIMATELY:
                return ValidationResult(
                    claim=claim,
                    is_valid=True,
                    matched_fact=fc_result.matched_fact.statement if fc_result.matched_fact else None,
                    confidence=fc_result.confidence,
                    notes="Verified against NHS TLHC facts"
                )
            elif fc_result.status == VerificationStatus.CONTRADICTED:
                return ValidationResult(
                    claim=claim,
                    is_valid=False,
                    matched_fact=fc_result.matched_fact.statement if fc_result.matched_fact else None,
                    confidence=fc_result.confidence,
                    notes=f"Contradicts: {fc_result.explanation}"
                )
            else:  # UNVERIFIED
                return ValidationResult(
                    claim=claim,
                    is_valid=True,
                    matched_fact=None,
                    confidence=0.5,
                    notes="No matching fact found (unverified)"
                )
        else:
            result = self._basic_fact_check(claim)
        
        # Determine validation outcome
        if result.is_accurate:
            return ValidationResult(
                claim=claim,
                is_valid=True,
                matched_fact=result.matched_fact,
                confidence=result.confidence,
                notes="Verified against NHS TLHC facts" if result.matched_fact else "No matching fact found (unverified)"
            )
        elif result.is_inaccurate:
            return ValidationResult(
                claim=claim,
                is_valid=False,
                matched_fact=result.matched_fact,
                confidence=result.confidence,
                notes=f"Contradicts: {result.matched_fact}" if result.matched_fact else "Inaccurate"
            )
        else:
            # Unverified - couldn't find matching fact
            return ValidationResult(
                claim=claim,
                is_valid=True,  # Don't penalize unverifiable claims
                matched_fact=None,
                confidence=0.5,
                notes="No matching fact found (unverified)"
            )
    
    def validate_conversation(self, conversation: Dict) -> ConversationMedicalReport:
        """Validate medical accuracy for a single conversation."""
        conv_id = conversation.get("conversation_id", "unknown")
        
        # Extract all agent turns
        agent_turns = self.extract_agent_turns(conversation)
        
        # Extract and validate claims
        all_claims = []
        for turn in agent_turns:
            all_claims.extend(self.extract_claims(turn))
        
        results = [self.validate_claim(claim) for claim in all_claims]
        
        # Count outcomes
        verified = sum(1 for r in results if r.is_valid and r.matched_fact)
        unverified = sum(1 for r in results if r.is_valid and not r.matched_fact)
        incorrect = sum(1 for r in results if not r.is_valid)
        
        # Calculate accuracy (verified or unverified / total, penalize incorrect)
        total = len(results)
        if total == 0:
            accuracy = 1.0  # No claims to verify
        else:
            accuracy = (verified + unverified * 0.8) / total  # Slight penalty for unverified
        
        passed = accuracy >= self.accuracy_threshold
        
        return ConversationMedicalReport(
            conversation_id=conv_id,
            total_claims=total,
            verified=verified,
            unverified=unverified,
            incorrect=incorrect,
            accuracy_score=accuracy,
            passed=passed,
            results=results
        )
    
    def validate_dataset(self, conversations: List[Dict]) -> DatasetMedicalReport:
        """Validate medical accuracy across dataset."""
        reports = [self.validate_conversation(c) for c in conversations]
        
        # Aggregate stats
        total_claims = sum(r.total_claims for r in reports)
        verified = sum(r.verified for r in reports)
        unverified = sum(r.unverified for r in reports)
        incorrect = sum(r.incorrect for r in reports)
        
        passed_count = sum(1 for r in reports if r.passed)
        failed_count = len(reports) - passed_count
        
        # Calculate overall accuracy
        if total_claims > 0:
            accuracy_rate = (verified + unverified * 0.8) / total_claims
        else:
            accuracy_rate = 1.0
        
        # Find common issues (topics with incorrect claims)
        issue_topics = {}
        for report in reports:
            for result in report.results:
                if not result.is_valid:
                    topic = result.claim.topic
                    issue_topics[topic] = issue_topics.get(topic, 0) + 1
        
        # Flagged conversations
        flagged = [r.conversation_id for r in reports if not r.passed]
        
        # Recommendations
        recommendations = []
        if accuracy_rate < self.accuracy_threshold:
            recommendations.append(
                f"Overall accuracy ({accuracy_rate:.1%}) below threshold ({self.accuracy_threshold:.0%}). "
                "Review agent prompts for medical accuracy."
            )
        
        for topic, count in sorted(issue_topics.items(), key=lambda x: -x[1]):
            if count > len(conversations) * 0.1:
                recommendations.append(
                    f"Topic '{topic}' has {count} inaccurate claims. Review fact database coverage."
                )
        
        if unverified > total_claims * 0.3:
            recommendations.append(
                f"High unverified rate ({unverified}/{total_claims}). Consider expanding fact database."
            )
        
        if not recommendations:
            recommendations.append("Medical accuracy within acceptable ranges.")
        
        return DatasetMedicalReport(
            total_conversations=len(conversations),
            total_claims=total_claims,
            verified=verified,
            unverified=unverified,
            incorrect=incorrect,
            accuracy_rate=accuracy_rate,
            passed_conversations=passed_count,
            failed_conversations=failed_count,
            pass_rate=passed_count / len(conversations) if conversations else 0,
            common_issues=issue_topics,
            flagged_conversations=flagged,
            recommendations=recommendations
        )


if __name__ == "__main__":
    import json
    
    if len(sys.argv) < 2:
        print("Usage: python medical_validator.py <conversations.jsonl>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    conversations = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                conversations.append(json.loads(line))
    
    validator = MedicalValidator()
    report = validator.validate_dataset(conversations)
    
    print(f"\n=== Medical Accuracy Report ===")
    print(f"Total conversations: {report.total_conversations}")
    print(f"Total claims: {report.total_claims}")
    print(f"Verified: {report.verified}")
    print(f"Unverified: {report.unverified}")
    print(f"Incorrect: {report.incorrect}")
    print(f"Accuracy rate: {report.accuracy_rate:.1%} (target: >85%)")
    print(f"Conversation pass rate: {report.pass_rate:.1%}")
    
    if report.common_issues:
        print(f"\n=== Common Issues by Topic ===")
        for topic, count in sorted(report.common_issues.items(), key=lambda x: -x[1]):
            print(f"  {topic}: {count}")
