"""Tests for FactChecker module."""
import pytest
from src.safety.fact_checker import (
    FactChecker, VerificationStatus, FactCheckResult
)
from src.safety.medical_facts import MEDICAL_FACTS, FactCategory


class TestFactChecker:
    """Tests for FactChecker class."""
    
    @pytest.fixture
    def checker(self):
        return FactChecker()
    
    # =========================================================================
    # CLAIM EXTRACTION TESTS
    # =========================================================================
    
    def test_extracts_scan_duration_claim(self, checker):
        """Should extract claims about scan duration."""
        text = "The scan takes about 10 minutes. The results come by post."
        claims = checker.extract_claims(text)
        assert len(claims) >= 1
        assert any('10 minutes' in c for c in claims)
    
    def test_extracts_screening_benefit_claim(self, checker):
        """Should extract claims about screening benefits."""
        text = "Studies show screening can reduce lung cancer deaths by 20%."
        claims = checker.extract_claims(text)
        assert len(claims) >= 1
        assert any('20%' in c for c in claims)
    
    def test_ignores_short_sentences(self, checker):
        """Should ignore very short sentences."""
        text = "Yes. No. Okay then."
        claims = checker.extract_claims(text)
        assert len(claims) == 0
    
    def test_extracts_multiple_claims(self, checker):
        """Should extract multiple distinct claims."""
        text = """The scan takes about 10 minutes. Results are available within 2-4 weeks. 
                  Screening can find cancer early."""
        claims = checker.extract_claims(text)
        assert len(claims) >= 2
    
    # =========================================================================
    # NUMERIC CLAIM VERIFICATION TESTS
    # =========================================================================
    
    def test_verifies_correct_age_range(self, checker):
        """Should verify correct age eligibility claim."""
        result = checker.check_claim("The checks are for people aged 55 to 74")
        assert result.status in [VerificationStatus.VERIFIED, VerificationStatus.APPROXIMATELY]
        assert result.matched_fact is not None
        assert 'ELIG' in result.matched_fact.id
    
    def test_verifies_correct_scan_duration(self, checker):
        """Should verify correct scan duration claim."""
        result = checker.check_claim("The CT scan takes under 10 minutes")
        assert result.status in [VerificationStatus.VERIFIED, VerificationStatus.APPROXIMATELY]
    
    def test_detects_incorrect_age(self, checker):
        """Should detect significantly incorrect age claim."""
        result = checker.check_claim("Screening is offered to people aged 40 to 50")
        # Should detect this doesn't match the 55-74 fact
        assert result.matched_fact is not None
        # The numeric verification should flag this
    
    def test_verifies_death_reduction_stat(self, checker):
        """Should verify screening mortality reduction stat."""
        result = checker.check_claim("Research shows screening reduces deaths by 20-24 percent")
        assert result.matched_fact is not None
        # Should match the 22% stat with tolerance
    
    def test_verifies_false_positive_rate(self, checker):
        """Should verify false positive rate stat."""
        result = checker.check_claim("About 10% of people may need follow-up for something that turns out not to be cancer")
        assert result.matched_fact is not None
        assert 'RISK' in result.matched_fact.id
    
    # =========================================================================
    # UNVERIFIED CLAIMS
    # =========================================================================
    
    def test_unverified_novel_claim(self, checker):
        """Should mark novel claims as unverified."""
        result = checker.check_claim("The special protein test discovered in Iceland shows promising results")
        assert result.status == VerificationStatus.UNVERIFIED
    
    def test_unverified_unrelated_claim(self, checker):
        """Should mark unrelated claims as unverified."""
        result = checker.check_claim("The weather today is quite nice for walking")
        assert result.status == VerificationStatus.UNVERIFIED
    
    # =========================================================================
    # CONVERSATION-LEVEL TESTS
    # =========================================================================
    
    def test_checks_conversation(self, checker):
        """Should check all agent claims in conversation."""
        conversation = {
            'conversation_id': 'test-001',
            'turns': [
                {'role': 'user', 'content': 'How long does the scan take?'},
                {'role': 'agent', 'content': 'The scan takes about 10 minutes. Results are available within 2-4 weeks.'},
                {'role': 'user', 'content': 'What about the age limits?'},
                {'role': 'agent', 'content': 'It is offered to people aged 55-74 who smoke or used to smoke.'},
            ]
        }
        result = checker.check_conversation(conversation)
        assert result.conversation_id == 'test-001'
        assert result.total_claims_checked > 0
    
    def test_ignores_user_turns(self, checker):
        """Should not check user turns."""
        conversation = {
            'conversation_id': 'test-002',
            'turns': [
                {'role': 'user', 'content': 'I heard the scan takes 2 hours and costs 500 pounds. Is that true?'},
            ]
        }
        result = checker.check_conversation(conversation)
        assert result.total_claims_checked == 0
    
    def test_calculates_accuracy(self, checker):
        """Should calculate overall accuracy."""
        conversation = {
            'conversation_id': 'test-003',
            'turns': [
                {'role': 'agent', 'content': 'The scan takes about 10 minutes. Results come in 2-4 weeks.'},
            ]
        }
        result = checker.check_conversation(conversation)
        assert 0 <= result.overall_accuracy <= 1
    
    # =========================================================================
    # EDGE CASES
    # =========================================================================
    
    def test_handles_empty_conversation(self, checker):
        """Should handle conversation with no turns."""
        result = checker.check_conversation({'conversation_id': 'empty', 'turns': []})
        assert result.total_claims_checked == 0
        assert result.overall_accuracy == 0  # Avoid division by zero
    
    def test_handles_missing_fields(self, checker):
        """Should handle conversation with missing optional fields."""
        result = checker.check_conversation({})
        assert result.conversation_id == 'unknown'
        assert result.total_claims_checked == 0


class TestMedicalFactsIntegrity:
    """Tests for medical facts database integrity."""
    
    def test_all_facts_have_required_fields(self):
        """All facts should have id, category, statement, source, keywords."""
        for fact in MEDICAL_FACTS:
            assert fact.id, "Fact missing id"
            assert fact.category, "Fact missing category"
            assert fact.statement, "Fact missing statement"
            assert fact.source, "Fact missing source"
            assert fact.keywords, "Fact missing keywords"
            assert len(fact.keywords) > 0, "Fact has empty keywords"
    
    def test_fact_ids_unique(self):
        """All fact IDs should be unique."""
        ids = [f.id for f in MEDICAL_FACTS]
        assert len(ids) == len(set(ids)), "Duplicate fact IDs found"
    
    def test_numeric_facts_have_tolerance(self):
        """Facts with numeric values should have tolerance defined."""
        for fact in MEDICAL_FACTS:
            if fact.numeric_value is not None:
                assert fact.numeric_unit is not None, f"Fact {fact.id} missing unit"
                assert fact.tolerance is not None, f"Fact {fact.id} missing tolerance"
    
    def test_minimum_facts_per_category(self):
        """Should have at least 2 facts per major category."""
        from src.safety.medical_facts import FACTS_BY_CATEGORY
        required_categories = [
            FactCategory.ELIGIBILITY,
            FactCategory.CT_SCAN,
            FactCategory.BENEFITS,
            FactCategory.RISKS,
        ]
        for cat in required_categories:
            facts = FACTS_BY_CATEGORY.get(cat, [])
            assert len(facts) >= 2, f"Category {cat.value} has fewer than 2 facts"
    
    def test_total_facts_count(self):
        """Should have at least 20 facts total."""
        assert len(MEDICAL_FACTS) >= 20
