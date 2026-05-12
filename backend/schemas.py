from typing import Dict, List, Optional

from pydantic import BaseModel


class ClaimRequest(BaseModel):
    claim: str
    trust_overrides: Optional[Dict[str, float]] = None
    # Optionally override the minimum source-trust floor for a specific domain.
    # Keys must match domain names in DOMAIN_SOURCE_REGISTRY:
    #   politics, science, health, finance, law, sports, history, general
    # Values are clamped to [0.0, 1.0] server-side.
    # Example: {"sports": 0.20} admits more (lower-trust) sources for a sports claim.


class EvidenceNodeRequest(BaseModel):
    source: str
    url: str = ""
    text: str
    status: str = "neutral"


class DeepDiveRequest(BaseModel):
    claim: str
    verdict: str
    evidence_nodes: List[EvidenceNodeRequest] = []
