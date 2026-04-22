"""Tests for diversity metrics module."""

import pytest
from src.evaluation.diversity_metrics import (
    DiversityAnalyzer,
    DiversityReport,
    tokenize,
    get_ngrams,
    sentence_bleu,
    load_conversations
)


class TestTokenization:
    """Test tokenization utilities."""
    
    def test_tokenize_basic(self):
        """Test basic tokenization."""
        tokens = tokenize("Hello, how are you?")
        assert tokens == ["hello", "how", "are", "you"]
    
    def test_tokenize_with_punctuation(self):
        """Test tokenization removes punctuation."""
        tokens = tokenize("I'm fine! Thanks...")
        assert "i" in tokens
        assert "m" in tokens
        assert "fine" in tokens
        assert "thanks" in tokens
    
    def test_tokenize_empty(self):
        """Test tokenization of empty string."""
        tokens = tokenize("")
        assert tokens == []
    
    def test_tokenize_preserves_numbers(self):
        """Test that numbers are preserved."""
        tokens = tokenize("The scan takes 10-15 minutes.")
        assert "10" in tokens
        assert "15" in tokens


class TestNgrams:
    """Test n-gram extraction."""
    
    def test_get_unigrams(self):
        """Test unigram extraction."""
        tokens = ["hello", "world", "test"]
        ngrams = get_ngrams(tokens, 1)
        assert ngrams == [("hello",), ("world",), ("test",)]
    
    def test_get_bigrams(self):
        """Test bigram extraction."""
        tokens = ["hello", "world", "test"]
        ngrams = get_ngrams(tokens, 2)
        assert ngrams == [("hello", "world"), ("world", "test")]
    
    def test_get_trigrams(self):
        """Test trigram extraction."""
        tokens = ["a", "b", "c", "d"]
        ngrams = get_ngrams(tokens, 3)
        assert ngrams == [("a", "b", "c"), ("b", "c", "d")]
    
    def test_get_ngrams_too_short(self):
        """Test n-gram extraction when input is too short."""
        tokens = ["hello"]
        ngrams = get_ngrams(tokens, 3)
        assert ngrams == []


class TestSentenceBleu:
    """Test BLEU score calculation."""
    
    def test_identical_sentences(self):
        """Test BLEU for identical sentences."""
        ref = ["hello", "world", "test"]
        cand = ["hello", "world", "test"]
        score = sentence_bleu(ref, cand)
        assert score > 0.9
    
    def test_different_sentences(self):
        """Test BLEU for completely different sentences."""
        ref = ["hello", "world", "test"]
        cand = ["foo", "bar", "baz"]
        score = sentence_bleu(ref, cand)
        assert score < 0.1
    
    def test_partial_overlap(self):
        """Test BLEU for partial overlap."""
        ref = ["hello", "world", "test", "example"]
        cand = ["hello", "world", "different", "example"]
        score = sentence_bleu(ref, cand)
        assert 0.3 < score < 0.8
    
    def test_empty_candidate(self):
        """Test BLEU with empty candidate."""
        ref = ["hello", "world"]
        cand = []
        score = sentence_bleu(ref, cand)
        assert score == 0.0


class TestDiversityAnalyzer:
    """Test DiversityAnalyzer class."""
    
    @pytest.fixture
    def analyzer(self):
        return DiversityAnalyzer(sample_size=50)
    
    @pytest.fixture
    def sample_conversations(self):
        """Create sample conversations for testing."""
        return [
            {
                "conversation_id": "conv1",
                "persona": "F",
                "turns": [
                    {"role": "agent", "content": "Hello, how can I help?"},
                    {"role": "patient", "content": "What's the point? The damage is already done."},
                    {"role": "agent", "content": "I understand your concern."},
                    {"role": "patient", "content": "It's too late for me now."},
                ]
            },
            {
                "conversation_id": "conv2",
                "persona": "A",
                "turns": [
                    {"role": "agent", "content": "Hello, how can I help?"},
                    {"role": "patient", "content": "I'm really worried about this."},
                    {"role": "agent", "content": "I understand your concern."},
                    {"role": "patient", "content": "What if they find something terrible?"},
                ]
            },
            {
                "conversation_id": "conv3",
                "persona": "F",
                "turns": [
                    {"role": "agent", "content": "Hi there, what brings you here?"},
                    {"role": "patient", "content": "I've smoked for decades, probably too late now."},
                    {"role": "agent", "content": "It's never too late for a health check."},
                    {"role": "patient", "content": "If I'm going to get it, I'm going to get it."},
                ]
            },
        ]
    
    def test_extract_texts(self, analyzer, sample_conversations):
        """Test text extraction by role."""
        texts = analyzer.extract_texts(sample_conversations, role="patient")
        assert len(texts) == 6  # 2 patient turns per conversation, 3 conversations
        assert "What's the point?" in texts[0]
    
    def test_extract_agent_texts(self, analyzer, sample_conversations):
        """Test agent text extraction."""
        texts = analyzer.extract_texts(sample_conversations, role="agent")
        assert len(texts) == 6
        assert "Hello" in texts[0]
    
    def test_calculate_self_bleu(self, analyzer, sample_conversations):
        """Test Self-BLEU calculation."""
        texts = analyzer.extract_texts(sample_conversations, role="patient")
        self_bleu = analyzer.calculate_self_bleu(texts)
        
        assert 0 <= self_bleu <= 1
    
    def test_calculate_distinct_n(self, analyzer, sample_conversations):
        """Test Distinct-n calculation."""
        texts = analyzer.extract_texts(sample_conversations, role="patient")
        
        distinct_1 = analyzer.calculate_distinct_n(texts, 1)
        distinct_2 = analyzer.calculate_distinct_n(texts, 2)
        
        assert 0 < distinct_1 <= 1
        assert 0 < distinct_2 <= 1
        # Distinct-1 should generally be higher than distinct-2
        assert distinct_1 >= distinct_2
    
    def test_calculate_vocabulary_stats(self, analyzer, sample_conversations):
        """Test vocabulary statistics."""
        texts = analyzer.extract_texts(sample_conversations, role="patient")
        vocab_size, total_tokens = analyzer.calculate_vocabulary_stats(texts)
        
        assert vocab_size > 0
        assert total_tokens > 0
        assert vocab_size <= total_tokens
    
    def test_analyze_full_report(self, analyzer, sample_conversations):
        """Test full analysis produces valid report."""
        report = analyzer.analyze(sample_conversations)
        
        assert isinstance(report, DiversityReport)
        assert 0 <= report.self_bleu <= 1
        assert 0 <= report.distinct_1 <= 1
        assert 0 <= report.distinct_2 <= 1
        assert 0 <= report.distinct_3 <= 1
        assert report.vocabulary_size > 0
        assert report.total_tokens > 0
        assert len(report.recommendations) > 0
    
    def test_per_persona_analysis(self, analyzer, sample_conversations):
        """Test per-persona breakdown."""
        report = analyzer.analyze(sample_conversations)
        
        assert "F" in report.per_persona
        assert "A" in report.per_persona
        assert report.per_persona["F"]["count"] == 2
        assert report.per_persona["A"]["count"] == 1
    
    def test_high_repetition_detection(self, analyzer):
        """Test detection of high repetition (high Self-BLEU)."""
        # Create highly repetitive conversations
        repetitive_convs = [
            {
                "conversation_id": f"conv{i}",
                "persona": "F",
                "turns": [
                    {"role": "patient", "content": "What's the point? The damage is already done."},
                ]
            }
            for i in range(20)
        ]
        
        report = analyzer.analyze(repetitive_convs)
        # High repetition should result in high Self-BLEU
        assert report.self_bleu > 0.5


class TestEdgeCases:
    """Test edge cases."""
    
    @pytest.fixture
    def analyzer(self):
        return DiversityAnalyzer()
    
    def test_empty_conversations(self, analyzer):
        """Test with empty conversation list."""
        report = analyzer.analyze([])
        assert report.self_bleu == 0.0
        assert report.vocabulary_size == 0
    
    def test_single_conversation(self, analyzer):
        """Test with single conversation."""
        convs = [{
            "conversation_id": "single",
            "persona": "X",
            "turns": [{"role": "patient", "content": "Hello there."}]
        }]
        
        report = analyzer.analyze(convs)
        assert isinstance(report, DiversityReport)
    
    def test_empty_turns(self, analyzer):
        """Test conversation with empty turns."""
        convs = [{
            "conversation_id": "empty",
            "persona": "X",
            "turns": []
        }]
        
        report = analyzer.analyze(convs)
        assert report.total_tokens == 0
