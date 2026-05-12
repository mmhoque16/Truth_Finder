"""
PageRank-based source authority ranking and evidence importance scoring.
Builds citation networks and ranks sources by their centrality and trustworthiness.
"""

import networkx as nx
from typing import List, Dict, Set, Tuple
from collections import defaultdict
import re


class SourceRankingGraph:
    """
    Builds and manages a citation graph for sources.
    Uses PageRank to determine source authority and importance.
    """
    
    def __init__(self, damping_factor: float = 0.85, max_iterations: int = 100):
        """
        Initialize the source ranking graph.
        
        Args:
            damping_factor: PageRank damping factor (0-1). Default 0.85.
            max_iterations: Max iterations for PageRank convergence
        """
        self.graph = nx.DiGraph()
        self.damping_factor = damping_factor
        self.max_iterations = max_iterations
        self.pagerank_scores = {}
        self.updated = False
    
    def add_source(self, source_name: str, base_trust_score: float = 0.5):
        """
        Add a source node to the graph.
        
        Args:
            source_name: Unique identifier for the source
            base_trust_score: Initial trust score (will be modified by PageRank)
        """
        self.graph.add_node(source_name, trust=base_trust_score)
        self.updated = False
    
    def add_citation(self, source_from: str, source_to: str, weight: float = 1.0):
        """
        Add a directed edge indicating citation relationship.
        source_from cites source_to, increasing source_to's authority.
        
        Args:
            source_from: Source that is citing
            source_to: Source being cited
            weight: Edge weight (higher = stronger citation influence)
        """
        if source_from not in self.graph:
            self.add_source(source_from)
        if source_to not in self.graph:
            self.add_source(source_to)
        
        # Add or update edge weight
        if self.graph.has_edge(source_from, source_to):
            self.graph[source_from][source_to]['weight'] += weight
        else:
            self.graph.add_edge(source_from, source_to, weight=weight)
        
        self.updated = False
    
    def add_co_occurrence(self, source1: str, source2: str, weight: float = 0.5):
        """
        Add bidirectional edges for sources that appear together 
        (co-occurring evidence). Weight less than citations.
        """
        self.add_citation(source1, source2, weight)
        self.add_citation(source2, source1, weight)
    
    def compute_pagerank(self):
        """
        Compute PageRank scores for all sources in the graph.
        This determines authority based on citation network structure.
        """
        if len(self.graph) == 0:
            return {}
        
        try:
            # Compute PageRank with weights
            self.pagerank_scores = nx.pagerank(
                self.graph,
                alpha=self.damping_factor,
                max_iter=self.max_iterations,
                weight='weight'
            )
            self.updated = True
        except nx.NetworkXError:
            # Fallback if computation fails
            self.pagerank_scores = {node: 1.0 / len(self.graph) for node in self.graph.nodes()}
        
        return self.pagerank_scores
    
    def get_source_rank(self, source_name: str) -> float:
        """
        Get PageRank score for a specific source.
        
        Returns:
            PageRank score (0-1, higher = more authoritative)
        """
        if not self.updated:
            self.compute_pagerank()
        
        return self.pagerank_scores.get(source_name, 0.0)
    
    def get_all_ranks(self) -> Dict[str, float]:
        """Get all PageRank scores sorted by authority."""
        if not self.updated:
            self.compute_pagerank()
        
        return dict(sorted(self.pagerank_scores.items(), key=lambda x: x[1], reverse=True))
    
    def combine_trust_and_pagerank(self, source_name: str, base_trust: float = None) -> float:
        """
        Combine base trust score with PageRank for final authority score.
        
        Args:
            source_name: Source identifier
            base_trust: Optional base trust score (0-1)
        
        Returns:
            Combined score (0-1)
        """
        base = base_trust or self.graph.nodes[source_name].get('trust', 0.5)
        pagerank = self.get_source_rank(source_name)
        
        # Weighted combination: 60% base trust, 40% PageRank
        return 0.6 * base + 0.4 * pagerank
    
    def get_influential_sources(self, top_k: int = 10) -> List[Tuple[str, float]]:
        """Get top K most influential sources by PageRank."""
        ranks = self.get_all_ranks()
        return sorted(ranks.items(), key=lambda x: x[1], reverse=True)[:top_k]
    
    def get_source_ego_network(self, source_name: str, radius: int = 1) -> Set[str]:
        """
        Get all sources within network distance radius of source_name.
        Useful for finding related authoritative sources.
        """
        if source_name not in self.graph:
            return {source_name}
        
        ego_graph = nx.ego_graph(self.graph, source_name, radius=radius, undirected=True)
        return set(ego_graph.nodes())
    
    def get_citation_count(self, source_name: str) -> int:
        """Count how many other sources cite this source."""
        return self.graph.in_degree(source_name)
    
    def get_citing_sources(self, source_name: str) -> List[str]:
        """Get list of sources that cite this source."""
        return list(self.graph.predecessors(source_name))


class EvidenceImportanceRanker:
    """
    Rank evidence snippets by importance based on:
    - Source authority (PageRank)
    - How many sources corroborate it
    - Position in evidence hierarchy
    """
    
    def __init__(self, source_graph: SourceRankingGraph = None):
        """
        Initialize the evidence ranker.
        
        Args:
            source_graph: Optional SourceRankingGraph for authority weighting
        """
        self.source_graph = source_graph
        self.evidence_citations = defaultdict(int)  # How many sources mention each piece of evidence
    
    def add_evidence_mention(self, evidence_text: str, source_name: str):
        """
        Record that a source mentioned this evidence.
        Multiple mentions increase importance.
        """
        # Normalize evidence text for comparison
        normalized = re.sub(r'\s+', ' ', evidence_text.strip()).lower()
        self.evidence_citations[normalized] += 1
    
    def rank_evidence(self, evidence_list: List[dict]) -> List[Tuple[float, dict]]:
        """
        Rank evidence snippets by importance.
        
        Args:
            evidence_list: List of evidence dicts with 'text' and 'source' fields
        
        Returns:
            List of (score, evidence_dict) sorted by score descending
        """
        scored = []
        
        for evidence in evidence_list:
            text = evidence.get('text', '')
            source = evidence.get('source', '')
            
            # Base score from citation count
            normalized = re.sub(r'\s+', ' ', text.strip()).lower()
            citation_count = self.evidence_citations.get(normalized, 1)
            citation_score = min(citation_count / 5, 1.0)  # Cap at 1.0
            
            # Source authority weight
            source_authority = 0.5  # Default
            if self.source_graph:
                source_authority = self.source_graph.get_source_rank(source)
            
            # Length bonus (longer, more specific snippets score higher)
            length_score = min(len(text.split()) / 50, 1.0)  # Cap at 50 words
            
            # Combined importance score
            importance = (
                0.4 * citation_score +
                0.4 * source_authority +
                0.2 * length_score
            )
            
            scored.append((importance, evidence))
        
        # Sort by score descending
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored
    
    def get_corroborating_evidence(self, evidence_text: str, threshold: int = 2) -> bool:
        """
        Check if evidence is corroborated by multiple sources.
        
        Args:
            evidence_text: Evidence snippet
            threshold: Minimum number of sources mentioning it
        
        Returns:
            True if corroborated by threshold+ sources
        """
        normalized = re.sub(r'\s+', ' ', evidence_text.strip()).lower()
        return self.evidence_citations.get(normalized, 0) >= threshold


def build_source_network_from_evidence(evidence_list: List[dict], base_trust_scores: Dict[str, float] = None) -> SourceRankingGraph:
    """
    Automatically build a SourceRankingGraph from evidence list.
    Uses co-occurrence of sources to infer relationships.
    
    Args:
        evidence_list: List of evidence dicts with 'source' and optionally 'text' fields
        base_trust_scores: Dict mapping source names to base trust scores
    
    Returns:
        Populated SourceRankingGraph
    """
    graph = SourceRankingGraph()
    
    # Add all sources
    for evidence in evidence_list:
        source = evidence.get('source', 'unknown')
        base_trust = base_trust_scores.get(source, 0.5) if base_trust_scores else 0.5
        graph.add_source(source, base_trust)
    
    # Add co-occurrence relationships
    for i, evidence1 in enumerate(evidence_list):
        for j, evidence2 in enumerate(evidence_list):
            if i < j:
                # Co-occurring sources reinforce each other
                source1 = evidence1.get('source', '')
                source2 = evidence2.get('source', '')
                if source1 and source2 and source1 != source2:
                    graph.add_co_occurrence(source1, source2, weight=0.3)
    
    return graph


def estimate_evidence_confidence_from_network(
    evidence: dict,
    source_graph: SourceRankingGraph,
    corroboration_count: int = 1
) -> float:
    """
    Estimate confidence in evidence based on source authority and corroboration.
    
    Args:
        evidence: Evidence dict with 'source' field
        source_graph: SourceRankingGraph for authority lookup
        corroboration_count: How many sources mention this evidence
    
    Returns:
        Confidence score (0-100)
    """
    source = evidence.get('source', 'unknown')
    source_authority = source_graph.get_source_rank(source)
    
    # Source authority: 40% weight
    authority_score = source_authority * 40
    
    # Corroboration: sources agreeing increases confidence by up to 40%
    corroboration_bonus = min(corroboration_count * 10, 40)
    
    # Base confidence: 20%
    base_score = 20
    
    total = authority_score + corroboration_bonus + base_score
    return min(total, 100)
