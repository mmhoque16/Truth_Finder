"""
Jaccard Similarity and related similarity metrics for evidence matching and deduplication.
Jaccard = |intersection| / |union|
"""

from typing import Set, List, Tuple
import re
from collections import Counter
import math


def jaccard_similarity(set1: Set, set2: Set) -> float:
    """
    Calculate Jaccard Similarity between two sets.
    
    Formula: |A ∩ B| / |A ∪ B|
    Range: 0 (completely different) to 1 (identical)
    
    Args:
        set1, set2: Sets to compare
    
    Returns:
        Jaccard similarity score [0, 1]
    """
    if not set1 or not set2:
        return 0.0
    
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    
    return intersection / union if union > 0 else 0.0


def jaccard_similarity_from_lists(list1: List, list2: List) -> float:
    """
    Calculate Jaccard Similarity from two lists (converts to sets).
    """
    return jaccard_similarity(set(list1), set(list2))


def weighted_jaccard_similarity(set1: Set, set2: Set, weights: dict = None) -> float:
    """
    Weighted Jaccard Similarity - gives more importance to certain tokens.
    
    Args:
        set1, set2: Sets to compare
        weights: Dictionary mapping items to weights (default: 1.0 for all)
    
    Returns:
        Weighted Jaccard similarity score
    """
    if not set1 or not set2:
        return 0.0
    
    if weights is None:
        weights = {}
    
    intersection = set1 & set2
    union = set1 | set2
    
    intersection_weight = sum(weights.get(item, 1.0) for item in intersection)
    union_weight = sum(weights.get(item, 1.0) for item in union)
    
    return intersection_weight / union_weight if union_weight > 0 else 0.0


def token_jaccard_similarity(text1: str, text2: str, stopwords: Set[str] = None) -> float:
    """
    Jaccard Similarity on token level (case-insensitive, filtered).
    
    Args:
        text1, text2: Text strings
        stopwords: Set of words to exclude
    
    Returns:
        Jaccard similarity between token sets
    """
    if stopwords is None:
        stopwords = set()
    
    def tokenize_and_filter(text):
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return set(t for t in tokens if len(t) > 2 and t not in stopwords)
    
    tokens1 = tokenize_and_filter(text1)
    tokens2 = tokenize_and_filter(text2)
    
    return jaccard_similarity(tokens1, tokens2)


def ngram_jaccard_similarity(text1: str, text2: str, n: int = 2) -> float:
    """
    Jaccard Similarity on n-gram level (sequences of n tokens).
    Captures phrase-level similarity better than single tokens.
    
    Args:
        text1, text2: Text strings
        n: N-gram size (default: 2 for bigrams)
    
    Returns:
        Jaccard similarity between n-gram sets
    """
    def get_ngrams(text):
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        tokens = [t for t in tokens if len(t) > 2]
        return set(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))
    
    ngrams1 = get_ngrams(text1)
    ngrams2 = get_ngrams(text2)
    
    return jaccard_similarity(ngrams1, ngrams2)


def character_ngram_jaccard(text1: str, text2: str, n: int = 3) -> float:
    """
    Jaccard Similarity on character n-gram level.
    Useful for fuzzy matching and typo tolerance.
    
    Args:
        text1, text2: Text strings
        n: Character n-gram size (default: 3)
    
    Returns:
        Jaccard similarity between character n-gram sets
    """
    def get_char_ngrams(text):
        text = text.lower().replace(" ", "")
        return set(text[i:i+n] for i in range(len(text) - n + 1) if len(text) >= n)
    
    ngrams1 = get_char_ngrams(text1)
    ngrams2 = get_char_ngrams(text2)
    
    return jaccard_similarity(ngrams1, ngrams2)


def cosine_similarity(text1: str, text2: str, stopwords: Set[str] = None) -> float:
    """
    Cosine Similarity - treats text as vectors in token space.
    Often works better than Jaccard for longer documents.
    
    Formula: (A · B) / (||A|| * ||B||)
    
    Args:
        text1, text2: Text strings
        stopwords: Set of words to exclude
    
    Returns:
        Cosine similarity score [0, 1]
    """
    if stopwords is None:
        stopwords = set()
    
    def tokenize_and_count(text):
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        tokens = [t for t in tokens if len(t) > 2 and t not in stopwords]
        return Counter(tokens)
    
    counter1 = tokenize_and_count(text1)
    counter2 = tokenize_and_count(text2)
    
    if not counter1 or not counter2:
        return 0.0
    
    # Dot product of vectors
    dot_product = sum(counter1[token] * counter2[token] for token in counter1 if token in counter2)
    
    # Magnitudes
    mag1 = math.sqrt(sum(count ** 2 for count in counter1.values()))
    mag2 = math.sqrt(sum(count ** 2 for count in counter2.values()))
    
    if mag1 == 0 or mag2 == 0:
        return 0.0
    
    return dot_product / (mag1 * mag2)


def tversky_similarity(set1: Set, set2: Set, alpha: float = 0.5, beta: float = 0.5) -> float:
    """
    Tversky Similarity - generalization of Jaccard with asymmetric weights.
    Allows penalizing false positives and false negatives differently.
    
    Formula: |A ∩ B| / (|A ∩ B| + α|A - B| + β|B - A|)
    Alpha=Beta=1 gives Jaccard. Alpha=Beta=0.5 gives Sørensen-Dice.
    
    Args:
        set1, set2: Sets to compare
        alpha, beta: Asymmetry weights (0-1)
    
    Returns:
        Tversky similarity score
    """
    if not set1 or not set2:
        return 0.0
    
    intersection = len(set1 & set2)
    set1_only = len(set1 - set2)
    set2_only = len(set2 - set1)
    
    denominator = intersection + alpha * set1_only + beta * set2_only
    
    return intersection / denominator if denominator > 0 else 0.0


def sorensen_dice_similarity(set1: Set, set2: Set) -> float:
    """
    Sørensen-Dice Coefficient - emphasis on overlap, less penalty for differences.
    Formula: 2|A ∩ B| / (|A| + |B|)
    
    Often performs better than Jaccard for clustering tasks.
    """
    if not set1 or not set2:
        return 0.0
    
    intersection = len(set1 & set2)
    total = len(set1) + len(set2)
    
    return (2 * intersection) / total if total > 0 else 0.0


def find_duplicate_sources(evidence_texts: List[str], threshold: float = 0.75) -> List[List[int]]:
    """
    Find groups of duplicate or highly similar evidence sources.
    
    Args:
        evidence_texts: List of text snippets
        threshold: Similarity threshold for considering texts as duplicates
    
    Returns:
        List of index groups that are duplicates
    """
    duplicates = []
    seen = set()
    
    for i in range(len(evidence_texts)):
        if i in seen:
            continue
        
        group = [i]
        for j in range(i + 1, len(evidence_texts)):
            if j in seen:
                continue
            
            similarity = ngram_jaccard_similarity(evidence_texts[i], evidence_texts[j], n=2)
            if similarity >= threshold:
                group.append(j)
                seen.add(j)
        
        if len(group) > 1:
            duplicates.append(group)
            seen.add(i)
    
    return duplicates


def deduplicate_evidence(evidence_list: List[dict], threshold: float = 0.75) -> List[dict]:
    """
    Remove duplicate evidence sources based on text similarity.
    Keeps the first occurrence from each duplicate group.
    
    Args:
        evidence_list: List of evidence dictionaries with 'text' field
        threshold: Similarity threshold
    
    Returns:
        Deduplicated list
    """
    if not evidence_list:
        return []
    
    texts = [e.get('text', '') for e in evidence_list]
    duplicate_groups = find_duplicate_sources(texts, threshold)
    
    indices_to_remove = set()
    for group in duplicate_groups:
        # Keep first, remove rest
        for idx in group[1:]:
            indices_to_remove.add(idx)
    
    return [e for i, e in enumerate(evidence_list) if i not in indices_to_remove]


def rank_similar_evidence(query: str, evidence_list: List[dict], top_k: int = 5) -> List[Tuple[int, float, dict]]:
    """
    Rank evidence by similarity to query using Jaccard + Cosine hybrid.
    
    Args:
        query: Query string
        evidence_list: List of evidence dicts with 'text' field
        top_k: Return top K results
    
    Returns:
        List of (index, score, evidence_dict) tuples, sorted by score descending
    """
    scored = []
    
    for idx, evidence in enumerate(evidence_list):
        text = evidence.get('text', '')
        
        # Combine Jaccard (for token overlap) and Cosine (for semantic similarity)
        jaccard_score = token_jaccard_similarity(query, text)
        cosine_score = cosine_similarity(query, text)
        
        # Weighted combination
        combined_score = 0.4 * jaccard_score + 0.6 * cosine_score
        scored.append((idx, combined_score, evidence))
    
    # Sort by score descending
    scored.sort(key=lambda x: x[1], reverse=True)
    
    return scored[:top_k]


def measure_claim_evidence_alignment(claim_tokens: Set[str], evidence_tokens: Set[str]) -> float:
    """
    Measure how well evidence tokens align with claim tokens.
    Higher score = evidence addresses the claim better.
    """
    if not claim_tokens:
        return 0.0
    
    # Jaccard similarity tells us overlap proportion
    jaccard = jaccard_similarity(claim_tokens, evidence_tokens)
    
    # Also measure whether evidence has mostly claim-related tokens
    if evidence_tokens:
        claim_token_ratio = len(claim_tokens & evidence_tokens) / len(evidence_tokens)
    else:
        claim_token_ratio = 0.0
    
    # Combine: favor evidence that is mostly on-topic
    return 0.5 * jaccard + 0.5 * claim_token_ratio
