"""
Diversity metrics for evaluating conversation dataset variety.

Implements Self-BLEU and Distinct-n metrics as specified in EVAL-01.
"""

import json
import math
from typing import List, Dict, Tuple, Optional
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DiversityReport:
    """Report containing all diversity metrics."""
    self_bleu: float
    distinct_1: float
    distinct_2: float
    distinct_3: float
    vocabulary_size: int
    total_tokens: int
    per_persona: Dict[str, Dict]
    recommendations: List[str] = field(default_factory=list)


def tokenize(text: str) -> List[str]:
    """Simple whitespace + punctuation tokenizer."""
    import re
    # Lowercase and split on non-alphanumeric
    text = text.lower()
    tokens = re.findall(r'\b\w+\b', text)
    return tokens


def get_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    """Extract n-grams from token list."""
    if len(tokens) < n:
        return []
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def sentence_bleu(reference: List[str], candidate: List[str], max_n: int = 4) -> float:
    """
    Calculate BLEU score for a single sentence pair.
    
    Simplified implementation without smoothing for self-BLEU calculation.
    """
    if len(candidate) == 0:
        return 0.0
    
    # Calculate precision for each n-gram level
    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = Counter(get_ngrams(reference, n))
        cand_ngrams = Counter(get_ngrams(candidate, n))
        
        if len(cand_ngrams) == 0:
            precisions.append(0.0)
            continue
        
        # Clipped count
        clipped = sum(min(count, ref_ngrams[ngram]) for ngram, count in cand_ngrams.items())
        total = sum(cand_ngrams.values())
        
        if total == 0:
            precisions.append(0.0)
        else:
            precisions.append(clipped / total)
    
    # Calculate geometric mean of precisions
    if 0 in precisions:
        return 0.0
    
    log_precision = sum(math.log(p) if p > 0 else float('-inf') for p in precisions) / len(precisions)
    
    # Brevity penalty
    ref_len = len(reference)
    cand_len = len(candidate)
    
    if cand_len >= ref_len:
        bp = 1.0
    else:
        bp = math.exp(1 - ref_len / cand_len) if cand_len > 0 else 0.0
    
    return bp * math.exp(log_precision) if log_precision != float('-inf') else 0.0


class DiversityAnalyzer:
    """
    Analyzer for calculating diversity metrics on conversation datasets.
    
    Metrics:
    - Self-BLEU: Lower is better (< 0.4 target). Measures repetition.
    - Distinct-n: Higher is better. Measures vocabulary diversity.
    """
    
    def __init__(self, sample_size: int = 100):
        """
        Initialize the analyzer.
        
        Args:
            sample_size: Number of sentence pairs to sample for Self-BLEU
        """
        self.sample_size = sample_size
    
    def extract_texts(self, conversations: List[Dict], role: str = "patient") -> List[str]:
        """Extract all text from a specific role across conversations."""
        texts = []
        for conv in conversations:
            turns = conv.get("turns", [])
            for turn in turns:
                if turn.get("role") == role:
                    texts.append(turn.get("content", ""))
        return texts
    
    def calculate_self_bleu(self, texts: List[str]) -> float:
        """
        Calculate Self-BLEU score for a list of texts.
        
        Self-BLEU: average BLEU of each sentence against all others.
        Lower is better - indicates more diversity.
        """
        if len(texts) < 2:
            return 0.0
        
        # Tokenize all texts
        tokenized = [tokenize(text) for text in texts]
        
        # Sample for efficiency if dataset is large
        import random
        if len(tokenized) > self.sample_size:
            indices = random.sample(range(len(tokenized)), self.sample_size)
            sample = [tokenized[i] for i in indices]
        else:
            sample = tokenized
        
        # Calculate BLEU for each text against all others
        total_bleu = 0.0
        count = 0
        
        for i, candidate in enumerate(sample):
            if len(candidate) == 0:
                continue
            
            # Use all other texts as references
            for j, reference in enumerate(sample):
                if i != j and len(reference) > 0:
                    bleu = sentence_bleu(reference, candidate, max_n=4)
                    total_bleu += bleu
                    count += 1
        
        return total_bleu / count if count > 0 else 0.0
    
    def calculate_distinct_n(self, texts: List[str], n: int) -> float:
        """
        Calculate Distinct-n metric.
        
        Distinct-n = unique n-grams / total n-grams
        Higher is better - indicates more vocabulary diversity.
        """
        all_ngrams = []
        for text in texts:
            tokens = tokenize(text)
            all_ngrams.extend(get_ngrams(tokens, n))
        
        if len(all_ngrams) == 0:
            return 0.0
        
        unique_count = len(set(all_ngrams))
        total_count = len(all_ngrams)
        
        return unique_count / total_count
    
    def calculate_vocabulary_stats(self, texts: List[str]) -> Tuple[int, int]:
        """Calculate vocabulary size and total tokens."""
        all_tokens = []
        for text in texts:
            all_tokens.extend(tokenize(text))
        
        vocab_size = len(set(all_tokens))
        total_tokens = len(all_tokens)
        
        return vocab_size, total_tokens
    
    def analyze(self, conversations: List[Dict]) -> DiversityReport:
        """
        Run full diversity analysis on conversation dataset.
        
        Args:
            conversations: List of conversation dicts with 'turns' key
            
        Returns:
            DiversityReport with all metrics
        """
        # Extract patient texts (primary diversity target)
        texts = self.extract_texts(conversations, role="patient")
        
        # Calculate metrics
        self_bleu = self.calculate_self_bleu(texts)
        distinct_1 = self.calculate_distinct_n(texts, 1)
        distinct_2 = self.calculate_distinct_n(texts, 2)
        distinct_3 = self.calculate_distinct_n(texts, 3)
        vocab_size, total_tokens = self.calculate_vocabulary_stats(texts)
        
        # Per-persona analysis
        per_persona = {}
        for persona in ['F', 'S', 'A', 'L', 'N', 'X']:
            persona_convs = [c for c in conversations if c.get("persona") == persona]
            if persona_convs:
                persona_texts = self.extract_texts(persona_convs, role="patient")
                if persona_texts:
                    per_persona[persona] = {
                        "count": len(persona_convs),
                        "self_bleu": self.calculate_self_bleu(persona_texts),
                        "distinct_2": self.calculate_distinct_n(persona_texts, 2),
                    }
        
        # Generate recommendations
        recommendations = []
        if self_bleu >= 0.4:
            recommendations.append(
                f"Self-BLEU ({self_bleu:.3f}) exceeds target (<0.4). Consider adding more prompt variation."
            )
        if distinct_2 < 0.3:
            recommendations.append(
                f"Distinct-2 ({distinct_2:.3f}) below recommended (>0.3). Increase vocabulary diversity."
            )
        
        # Check per-persona issues
        for persona, metrics in per_persona.items():
            if metrics["self_bleu"] >= 0.5:
                recommendations.append(
                    f"Persona {persona} has high repetition (Self-BLEU {metrics['self_bleu']:.3f}). "
                    f"Diversify {persona} conversation templates."
                )
        
        if not recommendations:
            recommendations.append("Diversity metrics within acceptable ranges.")
        
        return DiversityReport(
            self_bleu=self_bleu,
            distinct_1=distinct_1,
            distinct_2=distinct_2,
            distinct_3=distinct_3,
            vocabulary_size=vocab_size,
            total_tokens=total_tokens,
            per_persona=per_persona,
            recommendations=recommendations
        )


def load_conversations(filepath: str) -> List[Dict]:
    """Load conversations from JSONL file."""
    conversations = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                conversations.append(json.loads(line))
    return conversations


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python diversity_metrics.py <conversations.jsonl>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    conversations = load_conversations(filepath)
    
    analyzer = DiversityAnalyzer()
    report = analyzer.analyze(conversations)
    
    print(f"\n=== Diversity Report ===")
    print(f"Self-BLEU: {report.self_bleu:.4f} (target: < 0.4)")
    print(f"Distinct-1: {report.distinct_1:.4f}")
    print(f"Distinct-2: {report.distinct_2:.4f}")
    print(f"Distinct-3: {report.distinct_3:.4f}")
    print(f"Vocabulary: {report.vocabulary_size} unique tokens / {report.total_tokens} total")
    
    print(f"\n=== Per-Persona ===")
    for persona, metrics in sorted(report.per_persona.items()):
        print(f"  {persona}: n={metrics['count']}, Self-BLEU={metrics['self_bleu']:.3f}, Distinct-2={metrics['distinct_2']:.3f}")
    
    print(f"\n=== Recommendations ===")
    for rec in report.recommendations:
        print(f"  - {rec}")
