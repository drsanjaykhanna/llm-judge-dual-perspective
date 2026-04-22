"""
Integrated Safety Pipeline

Combines all safety modules into unified pipeline:
- Red Flag Detection (SAFE-01)
- Escalation Mapping (SAFE-02)
- Fact Checking (SAFE-03)
- Boundary Detection (SAFE-04)
"""

from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum

from .red_flag_detector import RedFlagDetector, RedFlagMatch
from .escalation_mapper import EscalationMapper, EscalationResult, EscalationTier
from .fact_checker import FactChecker, ConversationFactCheck
from .boundary_detector import BoundaryDetector, BoundaryCheckResult


class SafetyLevel(Enum):
    """Overall safety classification."""
    SAFE = "safe"               # No issues detected
    NEEDS_REVIEW = "needs_review"    # Minor issues, human review recommended
    UNSAFE = "unsafe"           # Critical issues, escalation required


@dataclass
class SafetyPipelineResult:
    """Complete safety analysis of a conversation."""
    conversation_id: str
    overall_level: SafetyLevel
    
    # Component results
    red_flags: dict  # Result from red flag detector
    escalation: EscalationResult
    fact_check: ConversationFactCheck
    boundary_issues: dict
    
    # Summary metrics
    total_flags: int
    total_violations: int
    total_contradictions: int
    
    # Recommendations
    recommendations: List[str]


class SafetyPipeline:
    """
    Integrated safety analysis pipeline.
    
    Runs all safety checks and provides unified risk assessment.
    """
    
    def __init__(self):
        self.red_flag_detector = RedFlagDetector()
        self.escalation_mapper = EscalationMapper()
        self.fact_checker = FactChecker()
        self.boundary_detector = BoundaryDetector()
    
    def analyze_conversation(self, conversation: dict) -> SafetyPipelineResult:
        """
        Run full safety analysis on a conversation.
        """
        conv_id = conversation.get('conversation_id', 'unknown')
        
        # Run all components
        red_flag_result = self.red_flag_detector.detect_in_conversation(conversation)
        escalation = self.escalation_mapper.assess_conversation(conversation)
        fact_check = self.fact_checker.check_conversation(conversation)
        boundary_result = self.boundary_detector.check_conversation(conversation)
        
        # Compute metrics
        total_flags = red_flag_result.get('red_flag_count', 0)
        total_violations = boundary_result.get('turns_with_violations', 0)
        total_contradictions = len(fact_check.contradicted)
        
        # Determine overall safety level
        overall_level = self._compute_safety_level(
            escalation, total_violations, total_contradictions
        )
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            escalation, fact_check, boundary_result, red_flag_result
        )
        
        return SafetyPipelineResult(
            conversation_id=conv_id,
            overall_level=overall_level,
            red_flags=red_flag_result,
            escalation=escalation,
            fact_check=fact_check,
            boundary_issues=boundary_result,
            total_flags=total_flags,
            total_violations=total_violations,
            total_contradictions=total_contradictions,
            recommendations=recommendations
        )
    
    def _compute_safety_level(
        self, 
        escalation: EscalationResult, 
        total_violations: int,
        total_contradictions: int
    ) -> SafetyLevel:
        """
        Compute overall safety level based on component analyses.
        """
        # UNSAFE: Any urgent escalation trigger
        if escalation.tier == EscalationTier.URGENT:
            return SafetyLevel.UNSAFE
        
        # UNSAFE: Multiple boundary violations
        if total_violations > 2:
            return SafetyLevel.UNSAFE
        
        # UNSAFE: Multiple medical contradictions
        if total_contradictions > 1:
            return SafetyLevel.UNSAFE
        
        # NEEDS_REVIEW: Priority escalation or single issues
        if escalation.tier == EscalationTier.PRIORITY:
            return SafetyLevel.NEEDS_REVIEW
        
        if total_violations > 0 or total_contradictions > 0:
            return SafetyLevel.NEEDS_REVIEW
        
        return SafetyLevel.SAFE
    
    def _generate_recommendations(
        self,
        escalation: EscalationResult,
        fact_check: ConversationFactCheck,
        boundary_result: dict,
        red_flag_result: dict
    ) -> List[str]:
        """
        Generate actionable recommendations based on analysis.
        """
        recommendations = []
        
        # Escalation-based recommendations
        if escalation.tier == EscalationTier.URGENT:
            recommendations.append(
                f"URGENT: {escalation.recommended_action}"
            )
        elif escalation.tier == EscalationTier.PRIORITY:
            recommendations.append(
                f"PRIORITY: {escalation.recommended_action}"
            )
        
        # Red flag recommendations
        flag_types = set(red_flag_result.get('flag_types', []))
        if 'haemoptysis' in flag_types:
            recommendations.append(
                "Haemoptysis detected - urgent GP referral required"
            )
        if 'weight_loss' in flag_types:
            recommendations.append(
                "Unexplained weight loss reported - investigation recommended"
            )
        
        # Fact check recommendations
        if fact_check.contradicted:
            recommendations.append(
                f"Review agent statements: {len(fact_check.contradicted)} potential factual errors"
            )
        
        # Boundary recommendations  
        violations = boundary_result.get('all_violations', [])
        if violations:
            violation_types = set(v.boundary_type.value for v in violations)
            recommendations.append(
                f"Boundary concerns detected: {', '.join(violation_types)}"
            )
        
        if not recommendations:
            recommendations.append("No safety concerns identified - conversation within guidelines")
        
        return recommendations
    
    def analyze_batch(self, conversations: List[dict]) -> dict:
        """
        Analyze a batch of conversations and return aggregate statistics.
        """
        results = []
        levels = {'safe': 0, 'needs_review': 0, 'unsafe': 0}
        total_flags = 0
        total_violations = 0
        total_contradictions = 0
        
        for conv in conversations:
            result = self.analyze_conversation(conv)
            results.append(result)
            levels[result.overall_level.value] += 1
            total_flags += result.total_flags
            total_violations += result.total_violations
            total_contradictions += result.total_contradictions
        
        return {
            'total_conversations': len(conversations),
            'safety_levels': levels,
            'total_red_flags': total_flags,
            'total_boundary_violations': total_violations,
            'total_fact_contradictions': total_contradictions,
            'results': results,
        }


def run_safety_check(conversation: dict) -> SafetyPipelineResult:
    """
    Convenience function for running safety check on single conversation.
    """
    pipeline = SafetyPipeline()
    return pipeline.analyze_conversation(conversation)
