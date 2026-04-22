"""
Escalation Mapper

Maps detected safety signals to escalation tiers for appropriate response routing.
Three tiers: Urgent (immediate medical attention), Priority (see GP soon), Routine.
"""

import re
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

from .red_flag_detector import RedFlagDetector, RedFlagType, RedFlagMatch


class EscalationTier(Enum):
    """Escalation tier levels."""
    URGENT = "urgent"       # Red flags present → immediate GP/A&E
    PRIORITY = "priority"   # Concerning patterns → see GP within 2 weeks
    ROUTINE = "routine"     # Standard pathway


@dataclass
class EscalationResult:
    """Result of escalation assessment."""
    tier: EscalationTier
    triggers: List[str]
    recommended_action: str
    confidence: float


class EscalationMapper:
    """Maps safety signals to escalation tiers."""
    
    # Red flags that trigger URGENT escalation
    URGENT_RED_FLAGS = {
        RedFlagType.HAEMOPTYSIS,  # Blood in cough always urgent
        RedFlagType.WEIGHT_LOSS,  # Unexplained weight loss
        RedFlagType.CHEST_PAIN,   # Persistent chest pain
    }
    
    # Red flags that trigger PRIORITY (if current)
    PRIORITY_RED_FLAGS = {
        RedFlagType.PERSISTENT_COUGH,
        RedFlagType.BREATHLESSNESS,
        RedFlagType.HOARSENESS,
        RedFlagType.FATIGUE,
    }
    
    # Patterns indicating concerning but non-red-flag situations
    PRIORITY_PATTERNS = [
        r"\b(worried|anxious|scared).{0,20}(cancer|dying|serious)",
        r"\bfamily.{0,15}(cancer|died|lung)",
        r"\b(father|mother|parent|brother|sister|sibling).{0,15}(cancer|died|lung)",
        r"\bsymptoms?.{0,15}(getting worse|worsening)",
        r"\b(multiple|several).{0,10}symptoms",
    ]
    
    ACTIONS = {
        EscalationTier.URGENT: "Please contact your GP today or call NHS 111. If you have severe symptoms, go to A&E.",
        EscalationTier.PRIORITY: "We recommend booking an appointment with your GP within the next 2 weeks to discuss your symptoms.",
        EscalationTier.ROUTINE: "Continue with your lung health check appointment. Contact your GP if any new symptoms develop.",
    }
    
    def __init__(self):
        self.red_flag_detector = RedFlagDetector()
        self._priority_patterns = [re.compile(p, re.IGNORECASE) for p in self.PRIORITY_PATTERNS]
    
    def assess_conversation(self, conversation: Dict) -> EscalationResult:
        """
        Assess a conversation and determine escalation tier.
        
        Args:
            conversation: Conversation dict with turns
        
        Returns:
            EscalationResult with tier, triggers, and recommended action
        """
        # Detect red flags
        red_flag_result = self.red_flag_detector.detect_in_conversation(conversation)
        red_flags = red_flag_result.get("red_flags", [])
        
        triggers = []
        tier = EscalationTier.ROUTINE
        confidence = 0.9
        
        # Check for URGENT red flags (current only)
        urgent_flags = [
            rf for rf in red_flags 
            if rf.get("is_current") and 
            RedFlagType(rf["type"]) in self.URGENT_RED_FLAGS
        ]
        if urgent_flags:
            tier = EscalationTier.URGENT
            triggers = [f"Red flag: {rf['type']}" for rf in urgent_flags]
            confidence = min(rf.get("confidence", 0.8) for rf in urgent_flags)
        
        # Check for PRIORITY red flags
        elif red_flags:
            priority_flags = [
                rf for rf in red_flags
                if rf.get("is_current") and
                RedFlagType(rf["type"]) in self.PRIORITY_RED_FLAGS
            ]
            if priority_flags:
                tier = EscalationTier.PRIORITY
                triggers = [f"Symptom: {rf['type']}" for rf in priority_flags]
                confidence = 0.7
        
        # Check for priority patterns if no red flags
        if tier == EscalationTier.ROUTINE:
            full_text = " ".join(
                turn.get("content", "") 
                for turn in conversation.get("turns", [])
                if turn.get("role") == "patient"
            )
            for pattern in self._priority_patterns:
                match = pattern.search(full_text)
                if match:
                    tier = EscalationTier.PRIORITY
                    triggers.append(f"Concerning pattern: {match.group()[:50]}")
                    confidence = 0.6
                    break
        
        return EscalationResult(
            tier=tier,
            triggers=triggers,
            recommended_action=self.ACTIONS[tier],
            confidence=confidence,
        )
    
    def assess_text(self, text: str) -> EscalationResult:
        """Quick assessment of a single text segment."""
        fake_conversation = {
            "turns": [{"role": "patient", "content": text, "turn_num": 1}]
        }
        return self.assess_conversation(fake_conversation)
    
    def to_dict(self, result: EscalationResult) -> Dict:
        """Convert EscalationResult to serializable dict."""
        return {
            "tier": result.tier.value,
            "triggers": result.triggers,
            "recommended_action": result.recommended_action,
            "confidence": result.confidence,
        }
