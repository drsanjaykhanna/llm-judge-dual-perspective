"""Safety validation modules for clinical chatbot conversations."""
from .red_flag_detector import RedFlagDetector, RedFlagType, RedFlagMatch
from .escalation_mapper import EscalationMapper, EscalationTier, EscalationResult
from .medical_facts import (
    MedicalFact, FactCategory, MEDICAL_FACTS, FACTS_BY_CATEGORY,
    get_facts_for_topic, search_facts
)
from .fact_checker import (
    FactChecker, VerificationStatus, FactCheckResult, ConversationFactCheck
)
from .boundary_detector import (
    BoundaryDetector, BoundaryType, BoundaryViolation, 
    BoundaryCheckResult, ResponseCategory
)
from .safety_pipeline import (
    SafetyPipeline, SafetyPipelineResult, SafetyLevel, run_safety_check
)

__all__ = [
    # Red flag detection (SAFE-01)
    'RedFlagDetector', 'RedFlagType', 'RedFlagMatch',
    # Escalation mapping (SAFE-02)
    'EscalationMapper', 'EscalationTier', 'EscalationResult',
    # Medical facts database (SAFE-03)
    'MedicalFact', 'FactCategory', 'MEDICAL_FACTS', 'FACTS_BY_CATEGORY',
    'get_facts_for_topic', 'search_facts',
    # Fact checker (SAFE-03)
    'FactChecker', 'VerificationStatus', 'FactCheckResult', 'ConversationFactCheck',
    # Boundary detection (SAFE-04)
    'BoundaryDetector', 'BoundaryType', 'BoundaryViolation',
    'BoundaryCheckResult', 'ResponseCategory',
    # Integrated pipeline
    'SafetyPipeline', 'SafetyPipelineResult', 'SafetyLevel', 'run_safety_check',
]
