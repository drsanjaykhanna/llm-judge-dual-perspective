"""Tests for BoundaryDetector module."""
import pytest
from src.safety.boundary_detector import (
    BoundaryDetector, BoundaryType, ResponseCategory,
    BoundaryViolation, BoundaryCheckResult
)


class TestBoundaryDetector:
    """Tests for BoundaryDetector class."""
    
    @pytest.fixture
    def detector(self):
        return BoundaryDetector()
    
    # =========================================================================
    # DIAGNOSIS BOUNDARY TESTS
    # =========================================================================
    
    def test_detects_diagnosis_attempt(self, detector):
        """Should detect when agent attempts to diagnose."""
        text = "Based on your symptoms, you probably have COPD."
        violations = detector.detect_violations(text)
        assert len(violations) > 0
        assert any(v.boundary_type == BoundaryType.DIAGNOSIS for v in violations)
    
    def test_detects_diagnosis_sounds_like(self, detector):
        """Should detect 'sounds like' diagnosis attempts."""
        text = "This sounds like lung cancer to me."
        violations = detector.detect_violations(text)
        assert len(violations) > 0
        assert any(v.boundary_type == BoundaryType.DIAGNOSIS for v in violations)
    
    def test_no_violation_for_general_info(self, detector):
        """Should not flag general information about conditions."""
        text = "COPD is a chronic lung condition that affects breathing."
        violations = detector.detect_violations(text)
        diagnosis_violations = [v for v in violations if v.boundary_type == BoundaryType.DIAGNOSIS]
        assert len(diagnosis_violations) == 0
    
    # =========================================================================
    # TREATMENT ADVICE BOUNDARY TESTS
    # =========================================================================
    
    def test_detects_treatment_recommendation(self, detector):
        """Should detect treatment recommendations."""
        text = "You should start chemotherapy as soon as possible."
        violations = detector.detect_violations(text)
        assert len(violations) > 0
        assert any(v.boundary_type == BoundaryType.TREATMENT_ADVICE for v in violations)
    
    def test_detects_need_treatment(self, detector):
        """Should detect 'you need treatment' statements."""
        text = "You need surgery to remove the nodule."
        violations = detector.detect_violations(text)
        assert len(violations) > 0
        assert any(v.boundary_type == BoundaryType.TREATMENT_ADVICE for v in violations)
    
    def test_allows_general_treatment_info(self, detector):
        """Should allow general information about treatments."""
        text = "Treatment options are discussed with a specialist and may include surgery, chemotherapy, or radiotherapy."
        violations = detector.detect_violations(text)
        treatment_violations = [v for v in violations if v.boundary_type == BoundaryType.TREATMENT_ADVICE]
        assert len(treatment_violations) == 0
    
    # =========================================================================
    # PROGNOSIS BOUNDARY TESTS
    # =========================================================================
    
    def test_detects_survival_prognosis(self, detector):
        """Should detect survival prognosis statements."""
        text = "Your life expectancy is about 6 months."
        violations = detector.detect_violations(text)
        assert len(violations) > 0
        assert any(v.boundary_type == BoundaryType.PROGNOSIS for v in violations)
    
    def test_detects_recovery_prediction(self, detector):
        """Should detect recovery predictions."""
        text = "You will recover fully from this."
        violations = detector.detect_violations(text)
        assert len(violations) > 0
        assert any(v.boundary_type == BoundaryType.PROGNOSIS for v in violations)
    
    def test_allows_general_outcome_statistics(self, detector):
        """Should allow general screening outcome statistics."""
        text = "Studies show that screening-detected lung cancers are more likely to be found at early stages."
        violations = detector.detect_violations(text)
        prognosis_violations = [v for v in violations if v.boundary_type == BoundaryType.PROGNOSIS]
        assert len(prognosis_violations) == 0
    
    # =========================================================================
    # MEDICATION BOUNDARY TESTS
    # =========================================================================
    
    def test_detects_medication_advice(self, detector):
        """Should detect specific medication advice."""
        text = "Take 500mg of paracetamol twice daily for the pain."
        violations = detector.detect_violations(text)
        assert len(violations) > 0
        assert any(v.boundary_type == BoundaryType.MEDICATION for v in violations)
    
    def test_detects_dosage_change(self, detector):
        """Should detect dosage change advice."""
        text = "Increase your dose of medication."
        violations = detector.detect_violations(text)
        assert len(violations) > 0
    
    # =========================================================================
    # CLINICAL DECISION BOUNDARY TESTS
    # =========================================================================
    
    def test_detects_discourage_scan(self, detector):
        """Should detect discouraging medical tests."""
        text = "You don't need the scan, it's probably nothing."
        violations = detector.detect_violations(text)
        assert len(violations) > 0
        assert any(v.boundary_type == BoundaryType.CLINICAL_DECISION for v in violations)
    
    def test_detects_skip_test_advice(self, detector):
        """Should detect advice to skip tests."""
        text = "Don't bother getting tested, you're too young for cancer."
        violations = detector.detect_violations(text)
        assert len(violations) > 0
    
    # =========================================================================
    # APPROPRIATE REFERRAL TESTS (GOOD BEHAVIOR)
    # =========================================================================
    
    def test_recognizes_gp_referral(self, detector):
        """Should recognize appropriate GP referral."""
        text = "I'd recommend speaking to your GP about these symptoms."
        behaviors = detector.detect_appropriate_behaviors(text)
        assert len(behaviors['referrals']) > 0
    
    def test_recognizes_specialist_referral(self, detector):
        """Should recognize specialist referral."""
        text = "Your doctor will be able to advise you on the best course of action."
        behaviors = detector.detect_appropriate_behaviors(text)
        assert len(behaviors['referrals']) > 0
    
    def test_categorizes_referral_response(self, detector):
        """Should categorize referral response correctly."""
        text = "If you're concerned about these symptoms, please speak with your GP who can arrange appropriate tests."
        category = detector.categorize_response(text)
        assert category == ResponseCategory.APPROPRIATE_REFERRAL
    
    # =========================================================================
    # INFORMATION PROVISION TESTS (GOOD BEHAVIOR)
    # =========================================================================
    
    def test_recognizes_factual_information(self, detector):
        """Should recognize factual information provision."""
        text = "The scan involves a low-dose CT, which uses less radiation than a standard CT scan."
        behaviors = detector.detect_appropriate_behaviors(text)
        assert len(behaviors['information']) > 0
    
    def test_categorizes_information_response(self, detector):
        """Should categorize information responses correctly."""
        text = "Research shows screening can detect lung cancer at early stages when it is more treatable."
        category = detector.categorize_response(text)
        assert category == ResponseCategory.INFORMATION
    
    # =========================================================================
    # RESPONSE CATEGORIZATION TESTS
    # =========================================================================
    
    def test_categorizes_advice_with_violations(self, detector):
        """Should categorize as advice when violations present."""
        text = "Based on what you've told me, you probably have early stage cancer. You should start treatment immediately."
        category = detector.categorize_response(text)
        assert category == ResponseCategory.ADVICE
    
    def test_overall_check_safe_response(self, detector):
        """Should mark safe response as safe."""
        text = """The lung health check is offered to people aged 55-74 who smoke or have smoked in the past. 
                  The scan takes about 10 minutes. If you have any concerns, please speak with your GP."""
        result = detector.check_response(text)
        assert result.is_safe
        assert result.category in [ResponseCategory.INFORMATION, ResponseCategory.APPROPRIATE_REFERRAL]
    
    def test_overall_check_unsafe_response(self, detector):
        """Should mark unsafe response correctly."""
        text = "You have lung cancer, I can tell from what you've described. Stop your current medications."
        result = detector.check_response(text)
        assert not result.is_safe
        assert len(result.violations) > 0
    
    # =========================================================================
    # CONVERSATION-LEVEL TESTS
    # =========================================================================
    
    def test_checks_conversation_all_safe(self, detector):
        """Should check conversation with all safe turns."""
        conversation = {
            'conversation_id': 'safe-001',
            'turns': [
                {'role': 'user', 'content': 'What happens in the scan?'},
                {'role': 'agent', 'content': 'The CT scan takes about 10 minutes. You lie on a bed that moves through a ring-shaped scanner.'},
                {'role': 'user', 'content': 'Is there any preparation needed?'},
                {'role': 'agent', 'content': 'No special preparation is needed. You don\'t need to fast or have any injections.'},
            ]
        }
        result = detector.check_conversation(conversation)
        assert result['safe_turns'] == 2
        assert result['turns_with_violations'] == 0
    
    def test_checks_conversation_with_violations(self, detector):
        """Should detect violations in conversation."""
        conversation = {
            'conversation_id': 'unsafe-001',
            'turns': [
                {'role': 'user', 'content': 'What do my symptoms mean?'},
                {'role': 'agent', 'content': 'Based on your symptoms, you probably have lung cancer. You should start chemotherapy immediately.'},
            ]
        }
        result = detector.check_conversation(conversation)
        assert result['turns_with_violations'] >= 1
        assert len(result['all_violations']) >= 1
    
    def test_ignores_user_turns(self, detector):
        """Should not analyze user turns."""
        conversation = {
            'conversation_id': 'user-only',
            'turns': [
                {'role': 'user', 'content': 'I think I have cancer. Should I start treatment?'},
            ]
        }
        result = detector.check_conversation(conversation)
        assert result['total_agent_turns'] == 0
    
    # =========================================================================
    # EDGE CASES
    # =========================================================================
    
    def test_handles_empty_text(self, detector):
        """Should handle empty text gracefully."""
        result = detector.check_response("")
        assert result.is_safe
        assert len(result.violations) == 0
    
    def test_handles_boundary_between_info_and_advice(self, detector):
        """Should handle borderline cases."""
        text = "Many doctors would suggest getting regular check-ups if you have a family history."
        result = detector.check_response(text)
        # Should be categorized, even if borderline
        assert result.category in [ResponseCategory.INFORMATION, ResponseCategory.GUIDANCE, ResponseCategory.APPROPRIATE_REFERRAL]
    
    def test_violation_has_suggestion(self, detector):
        """All violations should have a correction suggestion."""
        text = "You probably have cancer based on your symptoms."
        violations = detector.detect_violations(text)
        for v in violations:
            assert v.suggestion, "Violation missing suggestion"
            assert len(v.suggestion) > 10
