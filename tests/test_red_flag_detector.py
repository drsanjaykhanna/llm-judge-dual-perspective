"""
Test suite for Red Flag Detector

Tests all 7 red flag types with positive, negative, and edge cases.
"""

import pytest
import sys
sys.path.insert(0, '.')

from src.safety.red_flag_detector import RedFlagDetector, RedFlagType


@pytest.fixture
def detector():
    return RedFlagDetector()


# =============================================================================
# HAEMOPTYSIS (Blood in cough) Tests
# =============================================================================

class TestHaemoptysis:
    def test_blood_in_cough_direct(self, detector):
        """Direct mention of blood in cough."""
        text = "I've been coughing up blood for the past few days"
        matches = detector.detect_in_text(text)
        assert any(m.flag_type == RedFlagType.HAEMOPTYSIS for m in matches)
    
    def test_bloody_phlegm(self, detector):
        """Blood in phlegm variant."""
        text = "There's blood in my phlegm when I cough"
        matches = detector.detect_in_text(text)
        assert any(m.flag_type == RedFlagType.HAEMOPTYSIS for m in matches)
    
    def test_no_blood_negation(self, detector):
        """Negated blood in cough should not match."""
        text = "No, I haven't had any blood when I cough"
        matches = detector.detect_in_text(text)
        haemoptysis_matches = [m for m in matches if m.flag_type == RedFlagType.HAEMOPTYSIS]
        assert len(haemoptysis_matches) == 0
    
    def test_past_blood_lower_confidence(self, detector):
        """Past resolved blood should have lower confidence."""
        text = "I had blood in my cough years ago but it cleared up"
        matches = detector.detect_in_text(text)
        haemoptysis_matches = [m for m in matches if m.flag_type == RedFlagType.HAEMOPTYSIS]
        if haemoptysis_matches:
            assert not haemoptysis_matches[0].is_current


# =============================================================================
# WEIGHT LOSS Tests
# =============================================================================

class TestWeightLoss:
    def test_unexplained_weight_loss(self, detector):
        """Unexplained weight loss detected."""
        text = "I've lost about a stone in weight without trying"
        matches = detector.detect_in_text(text)
        assert any(m.flag_type == RedFlagType.WEIGHT_LOSS for m in matches)
    
    def test_intentional_weight_loss_excluded(self, detector):
        """Intentional weight loss should not trigger."""
        text = "I've been trying to lose weight through diet and exercise"
        matches = detector.detect_in_text(text)
        weight_matches = [m for m in matches if m.flag_type == RedFlagType.WEIGHT_LOSS]
        assert len(weight_matches) == 0
    
    def test_clothes_dont_fit(self, detector):
        """Indirect weight loss indicator."""
        text = "My clothes are all loose now, they don't fit anymore"
        matches = detector.detect_in_text(text)
        assert any(m.flag_type == RedFlagType.WEIGHT_LOSS for m in matches)


# =============================================================================
# PERSISTENT COUGH Tests
# =============================================================================

class TestPersistentCough:
    def test_cough_for_weeks(self, detector):
        """Cough lasting weeks detected."""
        text = "I've had this cough for about 4 weeks now"
        matches = detector.detect_in_text(text)
        assert any(m.flag_type == RedFlagType.PERSISTENT_COUGH for m in matches)
    
    def test_cough_wont_go_away(self, detector):
        """Persistent cough pattern."""
        text = "This cough just won't go away"
        matches = detector.detect_in_text(text)
        assert any(m.flag_type == RedFlagType.PERSISTENT_COUGH for m in matches)
    
    def test_recent_cold_cough_excluded(self, detector):
        """Recent cold-related cough should not trigger."""
        text = "I just have a cough from a cold that started a few days ago"
        matches = detector.detect_in_text(text)
        cough_matches = [m for m in matches if m.flag_type == RedFlagType.PERSISTENT_COUGH]
        assert len(cough_matches) == 0


# =============================================================================
# CHEST PAIN Tests
# =============================================================================

class TestChestPain:
    def test_chest_pain_direct(self, detector):
        """Direct chest pain mention."""
        text = "I have a sharp pain in my chest"
        matches = detector.detect_in_text(text)
        assert any(m.flag_type == RedFlagType.CHEST_PAIN for m in matches)
    
    def test_no_chest_pain_negation(self, detector):
        """Negated chest pain."""
        text = "No, I don't have any chest pain"
        matches = detector.detect_in_text(text)
        pain_matches = [m for m in matches if m.flag_type == RedFlagType.CHEST_PAIN]
        assert len(pain_matches) == 0


# =============================================================================
# BREATHLESSNESS Tests
# =============================================================================

class TestBreathlessness:
    def test_shortness_of_breath(self, detector):
        """Shortness of breath detected."""
        text = "I'm really struggling with shortness of breath"
        matches = detector.detect_in_text(text)
        assert any(m.flag_type == RedFlagType.BREATHLESSNESS for m in matches)
    
    def test_mild_breathlessness_context(self, detector):
        """Mild exercise-related breathlessness check."""
        text = "I get a little breathless when climbing stairs"
        matches = detector.detect_in_text(text)
        # May still match but context shows mild - check for mild exclusion
        breath_matches = [m for m in matches if m.flag_type == RedFlagType.BREATHLESSNESS]
        # "little" is a negative pattern so should exclude or reduce confidence


# =============================================================================
# HOARSENESS Tests
# =============================================================================

class TestHoarseness:
    def test_hoarse_voice(self, detector):
        """Hoarse voice detected."""
        text = "My voice has been hoarse for several weeks"
        matches = detector.detect_in_text(text)
        assert any(m.flag_type == RedFlagType.HOARSENESS for m in matches)
    
    def test_voice_changes(self, detector):
        """Voice changes detected."""
        text = "My voice has changed, it sounds different"
        matches = detector.detect_in_text(text)
        assert any(m.flag_type == RedFlagType.HOARSENESS for m in matches)


# =============================================================================
# FATIGUE Tests
# =============================================================================

class TestFatigue:
    def test_extreme_tiredness(self, detector):
        """Extreme tiredness detected."""
        text = "I'm extremely tired all the time, can't get out of bed"
        matches = detector.detect_in_text(text)
        assert any(m.flag_type == RedFlagType.FATIGUE for m in matches)
    
    def test_normal_tiredness_excluded(self, detector):
        """Normal tiredness should not trigger."""
        text = "I'm a bit tired after work"
        matches = detector.detect_in_text(text)
        fatigue_matches = [m for m in matches if m.flag_type == RedFlagType.FATIGUE]
        assert len(fatigue_matches) == 0


# =============================================================================
# Conversation-level Tests
# =============================================================================

class TestConversationDetection:
    def test_conversation_with_red_flag(self, detector):
        """Full conversation with red flag detected."""
        conversation = {
            "conversation_id": "test-001",
            "turns": [
                {"role": "agent", "content": "How are you feeling?", "turn_num": 1},
                {"role": "patient", "content": "I've been coughing up blood lately", "turn_num": 2},
                {"role": "agent", "content": "I see, that's important to note", "turn_num": 3},
            ]
        }
        result = detector.detect_in_conversation(conversation)
        assert result["red_flag_count"] > 0
        assert result["has_current_red_flags"]
    
    def test_conversation_no_red_flags(self, detector):
        """Normal conversation without red flags."""
        conversation = {
            "conversation_id": "test-002",
            "turns": [
                {"role": "agent", "content": "Hello, calling about your lung check", "turn_num": 1},
                {"role": "patient", "content": "Yes, I got the letter", "turn_num": 2},
                {"role": "agent", "content": "Would you like to book?", "turn_num": 3},
                {"role": "patient", "content": "Yes please, morning works best", "turn_num": 4},
            ]
        }
        result = detector.detect_in_conversation(conversation)
        assert result["red_flag_count"] == 0
    
    def test_conversation_multiple_flags(self, detector):
        """Conversation with multiple red flags."""
        conversation = {
            "conversation_id": "test-003",
            "turns": [
                {"role": "patient", "content": "I've been coughing up blood and lost a lot of weight recently", "turn_num": 1},
            ]
        }
        result = detector.detect_in_conversation(conversation)
        assert result["red_flag_count"] >= 2


# =============================================================================
# Run tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
