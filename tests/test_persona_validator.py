"""Tests for persona consistency validator."""

import pytest
from src.evaluation.persona_validator import (
    PersonaValidator,
    PersonaSignalMatch,
    ConsistencyReport,
    DatasetConsistencyReport
)


class TestPersonaValidator:
    """Test suite for PersonaValidator class."""
    
    @pytest.fixture
    def validator(self):
        return PersonaValidator()
    
    def test_detect_fatalistic_signals(self, validator):
        """Test detection of Fatalistic (F) persona signals."""
        text = "What's the point? The damage is already done after all these years of smoking."
        signals = validator.detect_signals(text)
        
        f_signals = [s for s in signals if s.persona == "F"]
        assert len(f_signals) >= 2
        assert any(s.signal_type == "core" for s in f_signals)
    
    def test_detect_stigmatized_signals(self, validator):
        """Test detection of Stigmatized (S) persona signals."""
        text = "I'm embarrassed, it's my own fault for smoking. Will they judge me? I don't want a lecture."
        signals = validator.detect_signals(text)
        
        s_signals = [s for s in signals if s.persona == "S"]
        assert len(s_signals) >= 3
    
    def test_detect_anxious_signals(self, validator):
        """Test detection of Anxious (A) persona signals."""
        text = "I'm really worried. Does this mean I'm already sick? Is it a death sentence?"
        signals = validator.detect_signals(text)
        
        a_signals = [s for s in signals if s.persona == "A"]
        assert len(a_signals) >= 2
    
    def test_detect_low_literacy_signals(self, validator):
        """Test detection of Low Health Literacy (L) signals."""
        text = "Can you explain in simple words? I don't understand big medical words. My daughter can help me."
        signals = validator.detect_signals(text)
        
        l_signals = [s for s in signals if s.persona == "L"]
        assert len(l_signals) >= 2
    
    def test_detect_non_engaged_signals(self, validator):
        """Test detection of Non-engaged (N) signals."""
        text = "I'm not really interested. Seems like a lot of bother. I haven't got the time."
        signals = validator.detect_signals(text)
        
        n_signals = [s for s in signals if s.persona == "N"]
        assert len(n_signals) >= 2
    
    def test_detect_neutral_signals(self, validator):
        """Test detection of Neutral (X) signals."""
        text = "What happens at the appointment? How long does it take? Can I bring someone?"
        signals = validator.detect_signals(text)
        
        x_signals = [s for s in signals if s.persona == "X"]
        assert len(x_signals) >= 2
    
    def test_validate_consistent_conversation(self, validator):
        """Test validation of consistent conversation."""
        conv = {
            "conversation_id": "test1",
            "persona": "F",
            "turns": [
                {"role": "agent", "content": "Hello, how can I help?"},
                {"role": "patient", "content": "What's the point? The damage is already done."},
                {"role": "agent", "content": "I understand how you feel."},
                {"role": "patient", "content": "It's too late for me now after all these years."},
            ]
        }
        
        report = validator.validate_conversation(conv)
        assert report.assigned_persona == "F"
        assert report.primary_detected == "F"
        assert report.consistency_score >= 0.5
        assert report.passed is True
    
    def test_validate_inconsistent_conversation(self, validator):
        """Test validation of inconsistent conversation."""
        conv = {
            "conversation_id": "test2",
            "persona": "F",  # Assigned fatalistic
            "turns": [
                {"role": "agent", "content": "Hello, how can I help?"},
                {"role": "patient", "content": "I'm really worried about this scan."},  # Actually anxious
                {"role": "agent", "content": "I understand."},
                {"role": "patient", "content": "What if they find something terrible?"},
            ]
        }
        
        report = validator.validate_conversation(conv)
        assert report.assigned_persona == "F"
        assert report.primary_detected == "A"  # Detected as anxious
        assert report.consistency_score < 0.5
    
    def test_validate_dataset(self, validator):
        """Test dataset-level validation."""
        convs = [
            {
                "conversation_id": "c1",
                "persona": "F",
                "turns": [
                    {"role": "patient", "content": "The damage is already done."}
                ]
            },
            {
                "conversation_id": "c2",
                "persona": "S",
                "turns": [
                    {"role": "patient", "content": "I'm embarrassed, it's my own fault."}
                ]
            },
        ]
        
        report = validator.validate_dataset(convs)
        
        assert report.total_conversations == 2
        assert "F" in report.per_persona
        assert "S" in report.per_persona
        assert len(report.recommendations) > 0
    
    def test_extract_patient_text(self, validator):
        """Test patient text extraction."""
        conv = {
            "turns": [
                {"role": "agent", "content": "Hello"},
                {"role": "patient", "content": "Hi there"},
                {"role": "agent", "content": "How can I help?"},
                {"role": "patient", "content": "I have a question"},
            ]
        }
        
        text = validator.extract_patient_text(conv)
        assert "Hi there" in text
        assert "I have a question" in text
        assert "Hello" not in text
    
    def test_calculate_consistency_no_signals(self, validator):
        """Test consistency calculation with no signals."""
        score, detected = validator.calculate_consistency("X", [])
        assert detected == "X"  # Neutral expected with no signals
        assert score >= 0.5
    
    def test_calculate_consistency_matched_signals(self, validator):
        """Test consistency calculation with matching signals."""
        signals = [
            PersonaSignalMatch("F", "core", "damage done", 0.8),
            PersonaSignalMatch("F", "supporting", "years", 0.4),
        ]
        
        score, detected = validator.calculate_consistency("F", signals)
        assert detected == "F"
        assert score > 0.8


class TestEdgeCases:
    """Test edge cases."""
    
    @pytest.fixture
    def validator(self):
        return PersonaValidator()
    
    def test_empty_conversation(self, validator):
        """Test with empty turns."""
        conv = {"conversation_id": "empty", "persona": "F", "turns": []}
        report = validator.validate_conversation(conv)
        assert isinstance(report, ConsistencyReport)
    
    def test_mixed_signals(self, validator):
        """Test conversation with multiple persona signals."""
        conv = {
            "conversation_id": "mixed",
            "persona": "F",
            "turns": [
                {"role": "patient", "content": "The damage is done. I'm also embarrassed about it."}
            ]
        }
        
        report = validator.validate_conversation(conv)
        # Should still detect primary persona
        assert report.primary_detected in ["F", "S"]
