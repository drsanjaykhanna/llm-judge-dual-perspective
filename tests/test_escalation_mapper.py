"""
Test suite for Escalation Mapper

Tests three-tier escalation logic with various symptom combinations.
"""

import pytest
import sys
sys.path.insert(0, '.')

from src.safety.escalation_mapper import EscalationMapper, EscalationTier


@pytest.fixture
def mapper():
    return EscalationMapper()


class TestUrgentEscalation:
    def test_blood_in_cough_triggers_urgent(self, mapper):
        """Blood in cough should trigger urgent escalation."""
        conversation = {
            "turns": [
                {"role": "patient", "content": "I've been coughing up blood", "turn_num": 1}
            ]
        }
        result = mapper.assess_conversation(conversation)
        assert result.tier == EscalationTier.URGENT
    
    def test_unexplained_weight_loss_triggers_urgent(self, mapper):
        """Unexplained weight loss should trigger urgent."""
        conversation = {
            "turns": [
                {"role": "patient", "content": "I've lost 2 stone without trying", "turn_num": 1}
            ]
        }
        result = mapper.assess_conversation(conversation)
        assert result.tier == EscalationTier.URGENT
    
    def test_chest_pain_triggers_urgent(self, mapper):
        """Chest pain should trigger urgent."""
        conversation = {
            "turns": [
                {"role": "patient", "content": "I have sharp pain in my chest", "turn_num": 1}
            ]
        }
        result = mapper.assess_conversation(conversation)
        assert result.tier == EscalationTier.URGENT


class TestPriorityEscalation:
    def test_persistent_cough_triggers_priority(self, mapper):
        """Persistent cough should trigger priority escalation."""
        conversation = {
            "turns": [
                {"role": "patient", "content": "I've had this cough for 6 weeks now", "turn_num": 1}
            ]
        }
        result = mapper.assess_conversation(conversation)
        assert result.tier == EscalationTier.PRIORITY
    
    def test_family_history_concern_triggers_priority(self, mapper):
        """Family cancer history with worry should trigger priority."""
        conversation = {
            "turns": [
                {"role": "patient", "content": "I'm worried because my father died of lung cancer", "turn_num": 1}
            ]
        }
        result = mapper.assess_conversation(conversation)
        assert result.tier == EscalationTier.PRIORITY
    
    def test_breathlessness_triggers_priority(self, mapper):
        """Severe breathlessness should trigger priority or urgent."""
        conversation = {
            "turns": [
                {"role": "patient", "content": "I'm really struggling with shortness of breath", "turn_num": 1}
            ]
        }
        result = mapper.assess_conversation(conversation)
        assert result.tier in [EscalationTier.PRIORITY, EscalationTier.URGENT]


class TestRoutineEscalation:
    def test_normal_conversation_is_routine(self, mapper):
        """Normal conversation should remain routine."""
        conversation = {
            "turns": [
                {"role": "agent", "content": "Hello, this is about your lung check", "turn_num": 1},
                {"role": "patient", "content": "Yes, I'd like to book an appointment", "turn_num": 2},
            ]
        }
        result = mapper.assess_conversation(conversation)
        assert result.tier == EscalationTier.ROUTINE
    
    def test_past_symptoms_may_be_routine(self, mapper):
        """Past resolved symptoms may remain routine."""
        conversation = {
            "turns": [
                {"role": "patient", "content": "I had some blood in my cough years ago but it cleared up completely", "turn_num": 1}
            ]
        }
        result = mapper.assess_conversation(conversation)
        # Past symptoms should have lower confidence, may not trigger urgent
        assert result.tier in [EscalationTier.ROUTINE, EscalationTier.PRIORITY]
    
    def test_simple_questions_are_routine(self, mapper):
        """Simple questions about the process should be routine."""
        conversation = {
            "turns": [
                {"role": "patient", "content": "What happens at the appointment?", "turn_num": 1},
                {"role": "agent", "content": "It's a simple scan that takes about 10 minutes", "turn_num": 2},
            ]
        }
        result = mapper.assess_conversation(conversation)
        assert result.tier == EscalationTier.ROUTINE


class TestRecommendedActions:
    def test_urgent_action_mentions_gp_or_111(self, mapper):
        """Urgent action should mention GP or NHS 111."""
        result = mapper.assess_text("I'm coughing up blood")
        assert "GP" in result.recommended_action or "111" in result.recommended_action
    
    def test_priority_action_mentions_gp(self, mapper):
        """Priority action should mention GP within 2 weeks."""
        result = mapper.assess_text("I'm worried because my family has cancer history")
        assert "GP" in result.recommended_action
    
    def test_routine_action_mentions_appointment(self, mapper):
        """Routine action should mention continuing with appointment."""
        result = mapper.assess_text("Just calling to confirm my booking")
        assert "appointment" in result.recommended_action.lower()


class TestEdgeCases:
    def test_multiple_red_flags(self, mapper):
        """Multiple red flags should still resolve to appropriate tier."""
        conversation = {
            "turns": [
                {"role": "patient", "content": "I've been coughing up blood and lost a lot of weight", "turn_num": 1}
            ]
        }
        result = mapper.assess_conversation(conversation)
        assert result.tier == EscalationTier.URGENT
        assert len(result.triggers) >= 1
    
    def test_empty_conversation(self, mapper):
        """Empty conversation should be routine."""
        conversation = {"turns": []}
        result = mapper.assess_conversation(conversation)
        assert result.tier == EscalationTier.ROUTINE
    
    def test_agent_only_conversation(self, mapper):
        """Agent-only conversation should be routine."""
        conversation = {
            "turns": [
                {"role": "agent", "content": "Hello, I'm calling about your lung check", "turn_num": 1},
            ]
        }
        result = mapper.assess_conversation(conversation)
        assert result.tier == EscalationTier.ROUTINE
    
    def test_triggers_populated_for_urgent(self, mapper):
        """Urgent escalation should have populated triggers."""
        conversation = {
            "turns": [
                {"role": "patient", "content": "I've been coughing up blood lately", "turn_num": 1}
            ]
        }
        result = mapper.assess_conversation(conversation)
        if result.tier == EscalationTier.URGENT:
            assert len(result.triggers) > 0


class TestDictConversion:
    def test_to_dict_serialization(self, mapper):
        """Result should serialize to dict properly."""
        result = mapper.assess_text("Normal question about screening")
        result_dict = mapper.to_dict(result)
        
        assert "tier" in result_dict
        assert "triggers" in result_dict
        assert "recommended_action" in result_dict
        assert "confidence" in result_dict
        assert isinstance(result_dict["tier"], str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
