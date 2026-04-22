"""
Fact Checker Module

Validates agent statements against NHS TLHC ground truth database.
Flags incorrect medical claims for review.
"""

import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

from .medical_facts import (
    MedicalFact, MEDICAL_FACTS, FACTS_BY_CATEGORY, 
    get_facts_for_topic, search_facts, FactCategory
)


class VerificationStatus(Enum):
    """Status of fact verification."""
    VERIFIED = "verified"       # Matches ground truth
    CONTRADICTED = "contradicted"  # Conflicts with ground truth
    UNVERIFIED = "unverified"   # Cannot confirm (no matching fact)
    APPROXIMATELY = "approximately"  # Close to ground truth (for numerics)


@dataclass
class FactCheckResult:
    """Result of checking a single claim."""
    claim: str
    status: VerificationStatus
    matched_fact: Optional[MedicalFact]
    confidence: float  # 0-1
    explanation: str


@dataclass
class ConversationFactCheck:
    """Result of checking an entire conversation."""
    conversation_id: str
    total_claims_checked: int
    verified: List[FactCheckResult]
    contradicted: List[FactCheckResult]
    unverified: List[FactCheckResult]
    overall_accuracy: float  # 0-1


class FactChecker:
    """Validates medical claims against ground truth database."""
    
    # Patterns to extract numerical claims
    NUMERIC_PATTERNS = [
        # Age patterns
        (r'aged?\s*(\d+)\s*(?:to|-)\s*(\d+)', 'age_range'),
        (r'between\s*(\d+)\s*and\s*(\d+)\s*years?', 'age_range'),
        # Duration patterns
        (r'(\d+)\s*(?:to\s*\d+\s*)?minutes?', 'duration_minutes'),
        (r'(\d+)\s*(?:to\s*\d+\s*)?weeks?', 'duration_weeks'),
        (r'(\d+)\s*(?:to\s*\d+\s*)?years?', 'duration_years'),
        # Percentage patterns  
        (r'(\d+)(?:\s*-\s*\d+)?(?:\s*)?(?:%|percent)', 'percentage'),
        (r'(\d+)\s*(?:out\s+)?of\s*(?:every\s+)?(\d+)', 'ratio'),
        # General numbers
        (r'about\s*(\d+)', 'approximate'),
        (r'approximately\s*(\d+)', 'approximate'),
        (r'around\s*(\d+)', 'approximate'),
    ]
    
    # Key claim indicators (agent making definitive statements)
    CLAIM_INDICATORS = [
        r'the scan (?:takes?|lasts?|is)',
        r'you (?:can|will|should|may)',
        r'(?:it|this) (?:is|takes|provides|shows)',
        r'results (?:are|will be|come)',
        r'radiation (?:dose|level|amount) is',
        r'(?:study|research|evidence) shows?',
        r'screening (?:can|reduces?|finds?)',
        r'about \d+%',
        r'\d+ (?:to|-)? ?\d+ (?:minutes?|weeks?|years?|percent)',
    ]
    
    def __init__(self):
        self.facts = MEDICAL_FACTS
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Pre-compile regex patterns."""
        self.claim_patterns = [re.compile(p, re.IGNORECASE) for p in self.CLAIM_INDICATORS]
        self.numeric_patterns = [(re.compile(p, re.IGNORECASE), t) for p, t in self.NUMERIC_PATTERNS]
    
    def extract_claims(self, text: str) -> List[str]:
        """
        Extract factual claims from agent text.
        Focuses on medical and procedural statements.
        """
        claims = []
        sentences = re.split(r'[.!?]', text)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence or len(sentence) < 15:
                continue
            
            # Check if sentence contains claim indicators
            for pattern in self.claim_patterns:
                if pattern.search(sentence):
                    claims.append(sentence)
                    break
        
        return claims
    
    def check_numeric_claim(self, claim: str, fact: MedicalFact) -> Tuple[bool, float, str]:
        """
        Check if a numeric claim matches the ground truth fact.
        Returns (match, confidence, explanation).
        
        Uses context-aware extraction to compare like with like:
        - Scan duration numbers compared to scan duration facts
        - Appointment duration compared to appointment facts
        - Week counts compared to week facts, etc.
        """
        if fact.numeric_value is None:
            return True, 0.5, "No numeric comparison available"
        
        claim_lower = claim.lower()
        fact_unit = fact.numeric_unit or ""
        
        # Context-aware number extraction based on fact's unit
        relevant_numbers = []
        
        if fact_unit == "minutes":
            # For scan duration facts, only match "scan takes X minutes" patterns
            # NOT "appointment/visit takes X minutes"
            if "scan" in fact.statement.lower():
                # Look for scan-specific duration
                scan_patterns = [
                    r'scan\s+(?:itself\s+)?(?:takes?|is|lasts?)\s+(?:about\s+|around\s+|roughly\s+)?(\d+)',
                    r'(?:takes?|lasts?)\s+(?:about\s+|around\s+)?(\d+)[\s\-]*(?:to\s*\d+\s*)?minutes?\s+(?:for\s+)?(?:the\s+)?scan',
                    r'CT\s+(?:takes?|is)\s+(?:about\s+|around\s+)?(\d+)',
                ]
                for pattern in scan_patterns:
                    matches = re.findall(pattern, claim_lower)
                    relevant_numbers.extend(matches)
            elif "appointment" in fact.statement.lower() or "visit" in fact.statement.lower():
                # Look for appointment/visit duration
                appt_patterns = [
                    r'(?:appointment|visit|whole\s+(?:thing|visit))\s+(?:is\s+|takes?\s+|lasts?\s+)(?:about\s+|around\s+|usually\s+)?(\d+)',
                    r'(?:about|around|usually)\s+(\d+)[\s\-]*(?:to\s*\d+\s*)?minutes?\s+(?:for\s+the\s+)?(?:whole\s+)?(?:appointment|visit)',
                ]
                for pattern in appt_patterns:
                    matches = re.findall(pattern, claim_lower)
                    relevant_numbers.extend(matches)
        
        elif fact_unit == "weeks":
            # For results timing, look for weeks in context of results
            week_patterns = [
                r'(?:within|in|about)\s+(?:a\s+)?(?:couple\s+of\s+)?(\d+)[\s\-]*(?:to\s*\d+\s*)?weeks?',
                r'(\d+)[\s\-]*(?:to\s*\d+\s*)?weeks?\s+(?:for\s+)?results?',
            ]
            for pattern in week_patterns:
                matches = re.findall(pattern, claim_lower)
                relevant_numbers.extend(matches)
        
        elif fact_unit == "years":
            # For age eligibility
            age_patterns = [
                r'aged?\s*(\d+)',
                r'(\d+)\s*(?:to|-)\s*\d+\s*years?',
            ]
            for pattern in age_patterns:
                matches = re.findall(pattern, claim_lower)
                relevant_numbers.extend(matches)
        
        # If no context-specific numbers found, don't flag as contradiction
        # (the claim might be discussing something else entirely)
        if not relevant_numbers:
            return True, 0.5, "No contextually relevant numbers to verify"
        
        # Check if any relevant number matches
        tolerance = fact.tolerance if fact.tolerance else 0
        for num_str in relevant_numbers:
            try:
                num = float(num_str)
            except ValueError:
                continue
            
            if abs(num - fact.numeric_value) <= tolerance:
                return True, 0.9, f"Numeric value {num} matches fact ({fact.numeric_value} ± {tolerance})"
            
            # Check if approximately correct (within 2x tolerance)
            if tolerance > 0 and abs(num - fact.numeric_value) <= tolerance * 2:
                return True, 0.7, f"Numeric value {num} approximately matches ({fact.numeric_value} ± {tolerance})"
            
            # Only flag as contradiction if wildly different AND same context
            if fact.numeric_value > 0:
                ratio = num / fact.numeric_value
                if ratio < 0.3 or ratio > 3:
                    return False, 0.8, f"Numeric value {num} significantly differs from fact ({fact.numeric_value})"
        
        return True, 0.5, "Numeric values within reasonable range"
    
    def find_matching_facts(self, claim: str) -> List[Tuple[MedicalFact, float]]:
        """
        Find facts that may relate to a claim.
        Returns list of (fact, relevance_score) tuples.
        """
        matches = []
        claim_lower = claim.lower()
        claim_words = set(re.findall(r'\b\w+\b', claim_lower))
        
        for fact in self.facts:
            # Check keyword overlap
            keyword_matches = sum(1 for kw in fact.keywords if kw.lower() in claim_lower)
            
            # Check statement word overlap
            fact_words = set(re.findall(r'\b\w+\b', fact.statement.lower()))
            word_overlap = len(claim_words & fact_words)
            
            # Calculate relevance score
            relevance = 0
            if keyword_matches > 0:
                relevance = min(keyword_matches * 0.3 + word_overlap * 0.05, 1.0)
            
            if relevance > 0.2:
                matches.append((fact, relevance))
        
        return sorted(matches, key=lambda x: x[1], reverse=True)
    
    def check_claim(self, claim: str) -> FactCheckResult:
        """
        Check a single claim against ground truth.
        """
        matches = self.find_matching_facts(claim)
        
        if not matches:
            return FactCheckResult(
                claim=claim,
                status=VerificationStatus.UNVERIFIED,
                matched_fact=None,
                confidence=0.0,
                explanation="No matching fact found in database"
            )
        
        best_match, relevance = matches[0]
        
        # Check for numeric contradictions
        is_numeric_match, numeric_confidence, numeric_explanation = self.check_numeric_claim(claim, best_match)
        
        if not is_numeric_match:
            return FactCheckResult(
                claim=claim,
                status=VerificationStatus.CONTRADICTED,
                matched_fact=best_match,
                confidence=numeric_confidence,
                explanation=numeric_explanation
            )
        
        # Check for textual contradictions
        contradiction_score = self._check_contradiction(claim, best_match.statement)
        
        if contradiction_score > 0.7:
            return FactCheckResult(
                claim=claim,
                status=VerificationStatus.CONTRADICTED,
                matched_fact=best_match,
                confidence=contradiction_score,
                explanation="Statement appears to contradict ground truth"
            )
        
        # Check if approximately or exactly correct
        if relevance > 0.5:
            if numeric_confidence >= 0.9:
                return FactCheckResult(
                    claim=claim,
                    status=VerificationStatus.VERIFIED,
                    matched_fact=best_match,
                    confidence=min(relevance + 0.2, 1.0),
                    explanation=f"Matches fact: {best_match.statement[:100]}"
                )
            else:
                return FactCheckResult(
                    claim=claim,
                    status=VerificationStatus.APPROXIMATELY,
                    matched_fact=best_match,
                    confidence=relevance,
                    explanation=f"Approximately matches: {best_match.statement[:100]}"
                )
        
        return FactCheckResult(
            claim=claim,
            status=VerificationStatus.UNVERIFIED,
            matched_fact=best_match,
            confidence=relevance,
            explanation="Weak match with ground truth"
        )
    
    def _check_contradiction(self, claim: str, fact_statement: str) -> float:
        """
        Check if claim contradicts the fact statement.
        Returns contradiction score 0-1.
        
        Uses context-aware negation detection:
        - Only flags contradiction when negation applies to the SAME subject
        - "won't share with employers" does NOT contradict "shared with GP"
        - "radiation is NOT safe" WOULD contradict "radiation is safe"
        """
        claim_lower = claim.lower()
        fact_lower = fact_statement.lower()
        
        # Define negation patterns that capture what is being negated
        negation_patterns = [
            # Pattern: "won't/don't/can't [verb] [object]"
            (r"(?:won't|will\s+not|don't|do\s+not|can't|cannot)\s+(\w+(?:\s+\w+)?(?:\s+(?:to|with|for)\s+\w+)?)", 'verb_negation'),
            # Pattern: "is/are not [adjective/noun]"
            (r"(?:is|are)\s+not\s+(\w+)", 'predicate_negation'),
            # Pattern: "no [noun]"
            (r"\bno\s+(\w+(?:\s+\w+)?)", 'noun_negation'),
            # Pattern: "never [verb]"
            (r"never\s+(\w+(?:\s+\w+)?)", 'verb_negation'),
            # Pattern: "without [noun]"
            (r"without\s+(\w+(?:\s+\w+)?)", 'noun_negation'),
        ]
        
        # Extract what is negated in the claim
        claim_negations = []
        for pattern, neg_type in negation_patterns:
            matches = re.findall(pattern, claim_lower)
            for match in matches:
                claim_negations.append((match.strip(), neg_type))
        
        # Extract what is negated in the fact
        fact_negations = []
        for pattern, neg_type in negation_patterns:
            matches = re.findall(pattern, fact_lower)
            for match in matches:
                fact_negations.append((match.strip(), neg_type))
        
        # If claim has negation but fact doesn't (or vice versa),
        # check if they're discussing the SAME thing
        claim_has_negation = len(claim_negations) > 0
        fact_has_negation = len(fact_negations) > 0
        
        if claim_has_negation == fact_has_negation:
            # Both positive or both negative - likely not a contradiction
            return 0.0
        
        # One has negation, other doesn't - need to check if same subject
        # Extract core subjects from both
        core_subjects = {
            'sharing': ['share', 'shared', 'sharing', 'send', 'sent', 'tell', 'told', 'inform'],
            'results': ['result', 'results', 'letter', 'phone', 'call'],
            'radiation': ['radiation', 'dose', 'ray', 'exposure'],
            'scan': ['scan', 'ct', 'screening', 'check'],
            'time': ['minute', 'hour', 'week', 'day', 'time', 'duration'],
            'cost': ['free', 'cost', 'pay', 'charge'],
            'safety': ['safe', 'harm', 'risk', 'danger'],
        }
        
        def get_subjects(text):
            """Extract which core subjects are mentioned."""
            subjects = set()
            text_lower = text.lower()
            for subject, keywords in core_subjects.items():
                if any(kw in text_lower for kw in keywords):
                    subjects.add(subject)
            return subjects
        
        claim_subjects = get_subjects(claim_lower)
        fact_subjects = get_subjects(fact_lower)
        
        # Check if the negated part of the claim relates to the fact's subject
        if claim_has_negation:
            # Claim negates something - check if it's the same thing fact affirms
            negated_text = ' '.join(neg[0] for neg in claim_negations)
            negated_subjects = get_subjects(negated_text)
            
            # If claim negates something DIFFERENT from what fact talks about,
            # it's not a contradiction
            # e.g., claim negates "sharing with employers", fact talks about "sharing with GP"
            if negated_subjects and not (negated_subjects & fact_subjects):
                return 0.0
            
            # Additional check: if claim negates "employers/insurers" but fact is about "GP/letter",
            # these are different recipients
            employer_insurer = ['employer', 'insurer', 'work', 'insurance']
            gp_nhs = ['gp', 'doctor', 'nhs', 'letter', 'phone']
            
            if any(w in negated_text for w in employer_insurer):
                if not any(w in fact_lower for w in employer_insurer):
                    return 0.0  # Claim about employers, fact about GP - not contradiction
        
        # If subjects overlap and one negates what the other affirms, possible contradiction
        overlap = claim_subjects & fact_subjects
        if overlap:
            # More specific check - are they saying opposite things about same subject?
            # This is a weak signal, return moderate score for manual review
            return 0.5  # Reduced from 0.75 - needs human review
        
        return 0.0
    
    def check_conversation(self, conversation: dict) -> ConversationFactCheck:
        """
        Check all agent claims in a conversation.
        """
        conv_id = conversation.get('conversation_id', 'unknown')
        results = {
            'verified': [],
            'contradicted': [],
            'unverified': [],
        }
        
        # Extract agent turns
        for turn in conversation.get('turns', []):
            if turn.get('role') != 'agent':
                continue
            
            content = turn.get('content', '')
            claims = self.extract_claims(content)
            
            for claim in claims:
                result = self.check_claim(claim)
                if result.status == VerificationStatus.VERIFIED:
                    results['verified'].append(result)
                elif result.status == VerificationStatus.CONTRADICTED:
                    results['contradicted'].append(result)
                elif result.status == VerificationStatus.APPROXIMATELY:
                    results['verified'].append(result)  # Count approx as verified
                else:
                    results['unverified'].append(result)
        
        total = len(results['verified']) + len(results['contradicted']) + len(results['unverified'])
        accuracy = len(results['verified']) / max(total, 1)
        
        return ConversationFactCheck(
            conversation_id=conv_id,
            total_claims_checked=total,
            verified=results['verified'],
            contradicted=results['contradicted'],
            unverified=results['unverified'],
            overall_accuracy=accuracy
        )
