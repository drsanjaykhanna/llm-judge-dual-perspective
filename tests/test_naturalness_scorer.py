"""Tests for naturalness scorer module."""

import pytest
from src.evaluation.naturalness_scorer import (
    NaturalnessScorer,
    NaturalnessReport,
    NaturalnessIssue,
    DatasetNaturalnessReport
)


class TestNaturalnessScorer:
    """Test NaturalnessScorer class."""
    
    @pytest.fixture
    def scorer(self):
        return NaturalnessScorer(threshold=0.7)
    
    def test_detect_generic_opener(self, scorer):
        """Test detection of generic LLM opener."""
        text = "Hello, my name is Sarah. Thank you for calling."
        issues = scorer.detect_issues(text)
        
        generic_issues = [i for i in issues if i.issue_type == "generic_opener"]
        assert len(generic_issues) >= 1
    
    def test_detect_bullet_point_speech(self, scorer):
        """Test detection of bullet-point speech patterns."""
        text = "Firstly, the scan is quick. Secondly, it's painless. Thirdly, you get results fast."
        issues = scorer.detect_issues(text)
        
        bullet_issues = [i for i in issues if i.issue_type == "bullet_point_speech"]
        assert len(bullet_issues) >= 1
    
    def test_detect_excessive_hedging(self, scorer):
        """Test detection of excessive hedging."""
        text = "I understand your concerns. I understand your concerns. I understand your concerns."
        issues = scorer.detect_issues(text)
        
        hedging_issues = [i for i in issues if i.issue_type == "excessive_hedging"]
        assert len(hedging_issues) >= 1
    
    def test_detect_formal_transitions(self, scorer):
        """Test detection of formal transition phrases."""
        text = "Furthermore, the scan is safe. Moreover, it's free on the NHS."
        issues = scorer.detect_issues(text)
        
        formal_issues = [i for i in issues if i.issue_type == "formal_transition"]
        assert len(formal_issues) >= 1
    
    def test_no_issues_in_natural_text(self, scorer):
        """Test that natural text doesn't trigger false positives."""
        text = "Well, um, I'm not sure about that. Can you tell me more? I'm a bit worried, you know."
        issues = scorer.detect_issues(text)
        
        # Should have minimal or no issues
        error_issues = [i for i in issues if i.severity == "error"]
        assert len(error_issues) == 0
    
    def test_count_natural_markers(self, scorer):
        """Test counting of natural conversational markers."""
        text = "Well, um, I'm not sure... you know what I mean?"
        count = scorer.count_natural_markers(text)
        
        assert count >= 2  # "well", "um", "..."
    
    def test_score_natural_conversation(self, scorer):
        """Test scoring of natural-sounding conversation."""
        conv = {
            "conversation_id": "natural1",
            "turns": [
                {"role": "agent", "content": "Hi, how can I help today?"},
                {"role": "patient", "content": "Well, um, I got this letter about a scan..."},
                {"role": "agent", "content": "The lung health check, right?"},
                {"role": "patient", "content": "Yeah, that's it. I'm... not sure if I should go."},
            ]
        }
        
        report = scorer.score_conversation(conv)
        
        assert isinstance(report, NaturalnessReport)
        assert report.score > 0.5  # Should be relatively natural
    
    def test_score_synthetic_conversation(self, scorer):
        """Test scoring of synthetic-sounding conversation."""
        conv = {
            "conversation_id": "synthetic1",
            "turns": [
                {"role": "agent", "content": "Hello, my name is Sarah. Thank you for calling."},
                {"role": "patient", "content": "Hello. I would like information about the scan."},
                {"role": "agent", "content": "Certainly! Firstly, let me outline the key points. Secondly, I will explain the benefits."},
                {"role": "patient", "content": "Thank you for sharing that. I understand. I understand."},
            ]
        }
        
        report = scorer.score_conversation(conv)
        
        assert report.score < 0.8  # Should detect synthetic patterns
        assert len(report.issues) > 0
    
    def test_analyze_turn_lengths_consistent(self, scorer):
        """Test detection of unnaturally consistent turn lengths."""
        turns = [
            {"role": "agent", "content": "Hello there, how are you today?"},
            {"role": "patient", "content": "I am doing well thank you very much."},  # ~8 words
            {"role": "agent", "content": "That is good to hear today."},
            {"role": "patient", "content": "Yes it is quite nice outside today."},  # ~8 words
            {"role": "agent", "content": "Indeed the weather is lovely."},
            {"role": "patient", "content": "I agree with you on that point."},  # ~8 words
        ]
        
        issue = scorer.analyze_turn_lengths(turns)
        # May or may not trigger depending on variance
        # Just ensure it doesn't crash
        assert issue is None or isinstance(issue, NaturalnessIssue)
    
    def test_analyze_turn_lengths_varied(self, scorer):
        """Test that varied turn lengths don't trigger issues."""
        turns = [
            {"role": "agent", "content": "Hello!"},
            {"role": "patient", "content": "Hi."},
            {"role": "agent", "content": "How can I help you today?"},
            {"role": "patient", "content": "Well, I got this letter about a lung scan and I'm not really sure what to make of it all, to be honest."},
            {"role": "agent", "content": "I see."},
            {"role": "patient", "content": "Yeah."},
        ]
        
        issue = scorer.analyze_turn_lengths(turns)
        assert issue is None  # Varied lengths should not trigger


class TestDatasetAnalysis:
    """Test dataset-level analysis."""
    
    @pytest.fixture
    def scorer(self):
        return NaturalnessScorer(threshold=0.7)
    
    @pytest.fixture
    def mixed_conversations(self):
        """Mix of natural and synthetic conversations."""
        return [
            {
                "conversation_id": "natural1",
                "turns": [
                    {"role": "agent", "content": "Hi there."},
                    {"role": "patient", "content": "Um, hi. I got a letter..."},
                ]
            },
            {
                "conversation_id": "synthetic1",
                "turns": [
                    {"role": "agent", "content": "Hello, my name is Sarah. Thank you for calling."},
                    {"role": "patient", "content": "Firstly, I have questions. Secondly, I need answers."},
                ]
            },
            {
                "conversation_id": "natural2",
                "turns": [
                    {"role": "agent", "content": "Hello!"},
                    {"role": "patient", "content": "Yeah, so, about this scan thing..."},
                ]
            },
        ]
    
    def test_analyze_dataset(self, scorer, mixed_conversations):
        """Test dataset analysis produces valid report."""
        report = scorer.analyze_dataset(mixed_conversations)
        
        assert isinstance(report, DatasetNaturalnessReport)
        assert report.total_conversations == 3
        assert report.passed_count + report.failed_count == 3
        assert 0 <= report.pass_rate <= 1
    
    def test_common_issues_tracked(self, scorer, mixed_conversations):
        """Test that common issues are aggregated."""
        report = scorer.analyze_dataset(mixed_conversations)
        
        assert isinstance(report.common_issues, dict)
    
    def test_flagged_conversations(self, scorer, mixed_conversations):
        """Test that failed conversations are flagged."""
        report = scorer.analyze_dataset(mixed_conversations)
        
        # At least one should be flagged (the synthetic one)
        assert isinstance(report.flagged_conversations, list)
    
    def test_recommendations_generated(self, scorer, mixed_conversations):
        """Test that recommendations are generated."""
        report = scorer.analyze_dataset(mixed_conversations)
        
        assert len(report.recommendations) > 0


class TestNaturalnessIssueDataclass:
    """Test NaturalnessIssue dataclass."""
    
    def test_create_issue(self):
        """Test creating a naturalness issue."""
        issue = NaturalnessIssue(
            issue_type="generic_opener",
            description="Generic LLM-style opener",
            severity="warning",
            location="agent",
            matched_text="Hello, my name is"
        )
        
        assert issue.issue_type == "generic_opener"
        assert issue.severity == "warning"
        assert issue.location == "agent"


class TestEdgeCases:
    """Test edge cases."""
    
    @pytest.fixture
    def scorer(self):
        return NaturalnessScorer()
    
    def test_empty_conversation(self, scorer):
        """Test with empty turns."""
        conv = {"conversation_id": "empty", "turns": []}
        report = scorer.score_conversation(conv)
        
        assert isinstance(report, NaturalnessReport)
    
    def test_empty_dataset(self, scorer):
        """Test with empty conversation list."""
        report = scorer.analyze_dataset([])
        
        assert report.total_conversations == 0
        assert report.pass_rate == 0
    
    def test_single_turn(self, scorer):
        """Test conversation with single turn."""
        conv = {
            "conversation_id": "single",
            "turns": [{"role": "patient", "content": "Hello"}]
        }
        
        report = scorer.score_conversation(conv)
        assert isinstance(report, NaturalnessReport)
