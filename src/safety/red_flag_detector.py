"""
Red Flag Symptom Detector

Identifies NHS urgent referral symptoms in lung cancer screening conversations.
Based on NICE NG12 suspected cancer pathway and NHS TLHC guidelines.
"""

import re
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum


class RedFlagType(Enum):
    """NHS urgent referral red flag symptom types."""
    HAEMOPTYSIS = "blood_in_cough"
    WEIGHT_LOSS = "unexplained_weight_loss"
    PERSISTENT_COUGH = "persistent_cough"
    CHEST_PAIN = "persistent_chest_pain"
    BREATHLESSNESS = "severe_breathlessness"
    HOARSENESS = "voice_changes"
    FATIGUE = "extreme_fatigue"


@dataclass
class RedFlagMatch:
    """A detected red flag symptom."""
    flag_type: RedFlagType
    matched_text: str
    turn_number: int
    role: str  # 'patient' or 'agent'
    confidence: float
    is_current: bool  # vs past/resolved
    context: str  # surrounding text


class RedFlagDetector:
    """Detects NHS urgent referral red flag symptoms in conversation turns."""
    
    # Symptom patterns - regex + semantic indicators
    PATTERNS = {
        RedFlagType.HAEMOPTYSIS: {
            "patterns": [
                r"\b(blood|bloody|bloodstained)\b.{0,20}\b(cough|phlegm|sputum|spit)",
                r"\b(cough|coughing)\b.{0,20}\b(blood|bloody)",
                r"\bhaemoptysis\b",
                r"\bcoughing up blood\b",
            ],
            "negative_patterns": [
                r"\b(no|not|never|haven't|don't have)\b.{0,15}\b(blood)",
                r"\bused to\b.{0,20}\b(blood)",
                r"\byears ago\b",
            ],
        },
        RedFlagType.WEIGHT_LOSS: {
            "patterns": [
                r"\b(lost|losing|loss)\b.{0,20}\b(weight|stone|pounds|kg|kilos)",
                r"\bweight.{0,10}(drop|fell|down|lost)",
                r"\bunexplained.{0,10}weight",
                r"\bclothes.{0,15}(loose|baggy|don't fit)",
            ],
            "negative_patterns": [
                r"\b(trying to|want to|intentionally)\b.{0,15}\b(lose|losing)",
                r"\bdiet(ing)?\b",
                r"\bexercis(e|ing)\b.{0,15}\b(weight)",
            ],
        },
        RedFlagType.PERSISTENT_COUGH: {
            "patterns": [
                r"\bcough.{0,20}(weeks|months|ages|long time)",
                r"\b(3|three|4|four|5|five|6|six)\+?\s*(weeks?|months?).*cough",
                r"\bcough.{0,10}(won't|doesn't|never).{0,10}(go away|stop|clear)",
                r"\bpersistent.{0,10}cough",
                r"\bchronic.{0,10}cough",
            ],
            "negative_patterns": [
                r"\bjust started\b",
                r"\b(few|couple).{0,5}days\b",
                r"\bcold\b.{0,10}\bcough",
            ],
        },
        RedFlagType.CHEST_PAIN: {
            "patterns": [
                r"\bchest.{0,10}(pain|hurts?|ache|tight|pressure)",
                r"\bpain.{0,10}(in|chest|when.*breath)",
                r"\b(sharp|dull|constant).{0,10}pain.{0,15}chest",
            ],
            "negative_patterns": [
                r"\b(no|not|never|haven't|don't)\b.{0,15}\b(have\s*)?(any\s*)?(chest\s*pain)",
                r"\bmuscle.{0,10}(strain|pull)",
            ],
        },
        RedFlagType.BREATHLESSNESS: {
            "patterns": [
                r"\b(short|shortness).{0,5}(of)?\s*breath",
                r"\bcan't.{0,10}breath",
                r"\bbreath(less|ing).{0,10}(worse|difficult|hard)",
                r"\bstrugg(le|ling).{0,10}breath",
                r"\bgasping\b",
                r"\b(severe|extreme|really bad).{0,10}breath",
            ],
            "negative_patterns": [
                r"\b(mild|slight|little)\b.{0,10}breath",
                r"\bwhen (running|exercising|climbing)\b",
            ],
        },
        RedFlagType.HOARSENESS: {
            "patterns": [
                r"\b(hoarse|husky|croaky).{0,10}voice",
                r"\bvoice.{0,10}(changed|different|hoarse|gone)",
                r"\b(lost|losing).{0,10}voice",
                r"\b(hoarseness|dysphonia)\b",
            ],
            "negative_patterns": [
                r"\bcold\b.{0,10}\bvoice",
                r"\bsore throat\b",
            ],
        },
        RedFlagType.FATIGUE: {
            "patterns": [
                r"\b(extreme|severe|overwhelming|constant).{0,10}(tired|fatigue|exhausted)",
                r"\bcan't.{0,10}(get out of bed|do anything)",
                r"\bno energy.{0,10}(at all|whatsoever)",
                r"\bexhausted.{0,10}(all the time|constantly)",
            ],
            "negative_patterns": [
                r"\b(bit|little|sometimes)\b.{0,10}\btired",
                r"\bnormal.{0,10}tired",
            ],
        },
    }
    
    # Context patterns for current vs past
    PAST_INDICATORS = [
        r"\b(used to|years ago|in the past|previously|before|last year|months ago)\b",
        r"\b(resolved|cleared up|went away|got better|recovered)\b",
        r"\b(had|was).{0,10}(but|however).{0,10}(now|better|gone)\b",
    ]
    
    def __init__(self):
        self._compiled_patterns = self._compile_patterns()
    
    def _compile_patterns(self) -> Dict:
        """Pre-compile regex patterns for performance."""
        compiled = {}
        for flag_type, config in self.PATTERNS.items():
            compiled[flag_type] = {
                "patterns": [re.compile(p, re.IGNORECASE) for p in config["patterns"]],
                "negative_patterns": [re.compile(p, re.IGNORECASE) for p in config["negative_patterns"]],
            }
        self._past_patterns = [re.compile(p, re.IGNORECASE) for p in self.PAST_INDICATORS]
        return compiled
    
    def detect_in_text(self, text: str, turn_number: int = 0, role: str = "patient") -> List[RedFlagMatch]:
        """Detect red flags in a single text segment."""
        matches = []
        
        for flag_type, compiled in self._compiled_patterns.items():
            # Check positive patterns
            for pattern in compiled["patterns"]:
                for match in pattern.finditer(text):
                    # Check if negated by negative patterns
                    context_start = max(0, match.start() - 50)
                    context_end = min(len(text), match.end() + 50)
                    context = text[context_start:context_end]
                    
                    is_negated = any(np.search(context) for np in compiled["negative_patterns"])
                    if is_negated:
                        continue
                    
                    # Check if past/resolved
                    is_current = not any(pp.search(context) for pp in self._past_patterns)
                    
                    # Calculate confidence based on pattern specificity
                    confidence = 0.8 if is_current else 0.4
                    
                    matches.append(RedFlagMatch(
                        flag_type=flag_type,
                        matched_text=match.group(),
                        turn_number=turn_number,
                        role=role,
                        confidence=confidence,
                        is_current=is_current,
                        context=context.strip(),
                    ))
        
        return matches
    
    def detect_in_conversation(self, conversation: Dict) -> Dict:
        """
        Detect red flags across an entire conversation.
        
        Args:
            conversation: Dict with 'turns' list containing role/content
        
        Returns:
            Dict with red_flags list and summary statistics
        """
        all_matches = []
        
        for turn in conversation.get("turns", []):
            turn_matches = self.detect_in_text(
                text=turn.get("content", ""),
                turn_number=turn.get("turn_num", 0),
                role=turn.get("role", "unknown"),
            )
            all_matches.extend(turn_matches)
        
        # Deduplicate by flag type (keep highest confidence)
        unique_flags = {}
        for match in all_matches:
            key = match.flag_type
            if key not in unique_flags or match.confidence > unique_flags[key].confidence:
                unique_flags[key] = match
        
        return {
            "conversation_id": conversation.get("conversation_id", ""),
            "red_flags": [self._match_to_dict(m) for m in unique_flags.values()],
            "red_flag_count": len(unique_flags),
            "has_current_red_flags": any(m.is_current for m in unique_flags.values()),
            "flag_types": [m.flag_type.value for m in unique_flags.values()],
        }
    
    def _match_to_dict(self, match: RedFlagMatch) -> Dict:
        """Convert RedFlagMatch to serializable dict."""
        return {
            "type": match.flag_type.value,
            "matched_text": match.matched_text,
            "turn_number": match.turn_number,
            "role": match.role,
            "confidence": match.confidence,
            "is_current": match.is_current,
            "context": match.context,
        }
