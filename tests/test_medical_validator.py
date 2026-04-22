"""Tests for medical accuracy validator."""

import pytest
from src.evaluation.medical_validator import (
    MedicalValidator,
    MedicalClaim,
    ValidationResult,
    ConversationMedicalReport,
    DatasetMedicalReport
)


class TestMedicalValidator:
    """Test suite for MedicalValidator class."""
    
    @pytest.fixture
    def validator(self):
        return MedicalValidator()
    
    def test_extract_claims_statistics(self, validator):
        """Test extraction of statistical claims."""
        turn = {
            "content": "The scan reduces lung cancer deaths by about 20%. Results come in about 2 weeks.",
            "turn_num": 1
        }
        
        claims = validator.extract_claims(turn)
        assert len(claims) >= 1
        assert any("20%" in c.text or "2 weeks" in c.text for c in claims)
    
    def test_extract_claims_procedure(self, validator):
        """Test extraction of procedure claims."""
        turn = {
            "content": "The low-dose CT scan takes about 10-15 minutes. The radiation dose is small.",
            "turn_num": 1
        }
        
        claims = validator.extract_claims(turn)
        assert len(claims) >= 1
        assert any("CT" in c.text or "radiation" in c.text.lower() for c in claims)
    
    def test_extract_claims_nhs_free(self, validator):
        """Test extraction of NHS cost claims."""
        turn = {
            "content": "The check is free on the NHS. You don't need to pay anything.",
            "turn_num": 1
        }
        
        claims = validator.extract_claims(turn)
        assert len(claims) >= 1
        assert any("free" in c.text.lower() for c in claims)
    
    def test_classify_topic_radiation(self, validator):
        """Test topic classification for radiation."""
        topic = validator._classify_topic("The radiation dose is about 1-2 millisieverts")
        assert topic == "radiation"
    
    def test_classify_topic_results(self, validator):
        """Test topic classification for results."""
        topic = validator._classify_topic("Results are sent by letter within 2 weeks")
        assert topic == "results"
    
    def test_classify_topic_benefits(self, validator):
        """Test topic classification for benefits."""
        topic = validator._classify_topic("Screening can reduce deaths by 20 percent")
        assert topic == "benefits"
    
    def test_validate_accurate_claim(self, validator):
        """Test validation of accurate claim."""
        claim = MedicalClaim(
            text="The scan is free on the NHS",
            topic="cost",
            turn_num=1
        )
        
        result = validator.validate_claim(claim)
        # Should be valid (matches NHS TLHC facts)
        assert isinstance(result, ValidationResult)
    
    def test_validate_conversation(self, validator):
        """Test conversation-level validation."""
        conv = {
            "conversation_id": "test1",
            "turns": [
                {"role": "agent", "content": "The scan is free on the NHS and takes about 10 minutes.", "turn_num": 1},
                {"role": "patient", "content": "Thanks", "turn_num": 2},
                {"role": "agent", "content": "Results come in about 1-2 weeks by letter.", "turn_num": 3},
            ]
        }
        
        report = validator.validate_conversation(conv)
        
        assert isinstance(report, ConversationMedicalReport)
        assert report.conversation_id == "test1"
        assert report.total_claims >= 1
        assert 0 <= report.accuracy_score <= 1
    
    def test_validate_dataset(self, validator):
        """Test dataset-level validation."""
        convs = [
            {
                "conversation_id": "c1",
                "turns": [
                    {"role": "agent", "content": "The scan takes about 10 minutes.", "turn_num": 1}
                ]
            },
            {
                "conversation_id": "c2",
                "turns": [
                    {"role": "agent", "content": "Results come in 2 weeks.", "turn_num": 1}
                ]
            }
        ]
        
        report = validator.validate_dataset(convs)
        
        assert isinstance(report, DatasetMedicalReport)
        assert report.total_conversations == 2
        assert 0 <= report.accuracy_rate <= 1
        assert len(report.recommendations) > 0
    
    def test_extract_agent_turns(self, validator):
        """Test extraction of agent turns only."""
        conv = {
            "turns": [
                {"role": "agent", "content": "Hello", "turn_num": 1},
                {"role": "patient", "content": "Hi", "turn_num": 2},
                {"role": "agent", "content": "How can I help?", "turn_num": 3},
            ]
        }
        
        agent_turns = validator.extract_agent_turns(conv)
        assert len(agent_turns) == 2
        assert all(t["role"] == "agent" for t in agent_turns)
    
    def test_no_claims_conversation(self, validator):
        """Test conversation with no extractable claims."""
        conv = {
            "conversation_id": "no_claims",
            "turns": [
                {"role": "agent", "content": "Hello, how are you today?", "turn_num": 1},
                {"role": "patient", "content": "I'm fine thanks", "turn_num": 2},
            ]
        }
        
        report = validator.validate_conversation(conv)
        assert report.total_claims == 0
        assert report.accuracy_score == 1.0  # No claims = perfect accuracy


class TestMedicalClaimDataclass:
    """Test MedicalClaim dataclass."""
    
    def test_create_claim(self):
        """Test creating a medical claim."""
        claim = MedicalClaim(
            text="The scan takes 10 minutes",
            topic="procedure",
            turn_num=3
        )
        
        assert claim.text == "The scan takes 10 minutes"
        assert claim.topic == "procedure"
        assert claim.turn_num == 3


class TestValidationResultDataclass:
    """Test ValidationResult dataclass."""
    
    def test_create_valid_result(self):
        """Test creating a valid result."""
        claim = MedicalClaim("test", "general", 1)
        result = ValidationResult(
            claim=claim,
            is_valid=True,
            matched_fact="Matching fact here",
            confidence=0.9,
            notes="Verified"
        )
        
        assert result.is_valid is True
        assert result.confidence == 0.9
