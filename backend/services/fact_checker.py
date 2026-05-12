import html
import json
import re
import subprocess
from datetime import datetime
from functools import lru_cache
from typing import Dict, List, Set
from urllib.parse import urlparse
from urllib.request import urlopen as _urlopen, Request as _URLRequest
from urllib.error import URLError, HTTPError

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity
except ImportError:
    TfidfVectorizer = None
    sklearn_cosine_similarity = None

try:
    import trafilatura as _trafilatura
except ImportError:
    _trafilatura = None

# ---------------------------------------------------------------------------
# NLI (Natural Language Inference) model — loaded lazily on first use.
# Model: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (~350 MB, runs on CPU)
# Trained on MNLI + FEVER (fact-verification) + ANLI datasets.
# FEVER training makes it significantly more accurate on real news fact claims
# compared to general NLI models.
# Understands tense, modality, agent/patient, negation scope natively.
# ---------------------------------------------------------------------------
_nli_pipeline = None
_nli_load_attempted = False

def _get_nli_pipeline():
    global _nli_pipeline, _nli_load_attempted
    if _nli_load_attempted:
        return _nli_pipeline
    _nli_load_attempted = True
    try:
        from transformers import pipeline as hf_pipeline
        # zero-shot-classification: the task this model was trained and published for.
        # Passes (premise=evidence, hypothesis=candidate_label) internally using the
        # model's NLI head — the correct interface for MNLI+FEVER+ANLI models.
        _nli_pipeline = hf_pipeline(
            "zero-shot-classification",
            model="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
            device=-1,          # CPU; change to 0 for GPU
            batch_size=1,
        )
        print("[NLI] MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli loaded successfully.")
    except Exception as exc:
        print(f"[NLI] Could not load NLI model: {exc}")
        _nli_pipeline = None
    return _nli_pipeline

try:
    import spacy_nlp
    from similarity import (
        cosine_similarity,
        jaccard_similarity,
        measure_claim_evidence_alignment,
        ngram_jaccard_similarity,
        rank_similar_evidence,
        token_jaccard_similarity,
        deduplicate_evidence,
    )
    from config import (
        COMPETITION_CONTEXT_TOKENS,
        COUNTRY_CURRENCY_MAP,
        COUNTRY_EQUIVALENTS,
        EVIDENCE_VERDICTS,
        LLM_MODEL,
        LLM_STATUS,
        LOCAL_WIKI_TRUST_SCORE,
        NEGATION_TERMS,
        REGION_CONTEXT_TOKENS,
        REGION_EQUIVALENTS,
        REGION_PARENT,
        RELATION_BOUNDARY_TOKENS,
        STOPWORDS,
        TOKEN_EQUIVALENTS,
        TRUST_SCORES,
        WIKI_PAGES_DIR,
        WINNER_CANDIDATE_STOPWORDS,
        WINNER_RELATION_TOKENS,
        client,
        evidence_importance_ranker,
        source_ranking_graph,
        source_trust_scores,
    )
    from schemas import ClaimRequest, DeepDiveRequest
except ImportError:
    from .. import spacy_nlp
    from ..similarity import (
        cosine_similarity,
        jaccard_similarity,
        measure_claim_evidence_alignment,
        ngram_jaccard_similarity,
        rank_similar_evidence,
        token_jaccard_similarity,
        deduplicate_evidence,
    )
    from ..config import (
        COMPETITION_CONTEXT_TOKENS,
        COUNTRY_CURRENCY_MAP,
        COUNTRY_EQUIVALENTS,
        EVIDENCE_VERDICTS,
        LLM_MODEL,
        LLM_STATUS,
        LOCAL_WIKI_TRUST_SCORE,
        NEGATION_TERMS,
        REGION_CONTEXT_TOKENS,
        REGION_EQUIVALENTS,
        REGION_PARENT,
        RELATION_BOUNDARY_TOKENS,
        STOPWORDS,
        TOKEN_EQUIVALENTS,
        TRUST_SCORES,
        WIKI_PAGES_DIR,
        WINNER_CANDIDATE_STOPWORDS,
        WINNER_RELATION_TOKENS,
        client,
        evidence_importance_ranker,
        source_ranking_graph,
        source_trust_scores,
    )
    from ..schemas import ClaimRequest, DeepDiveRequest

DDGS = None

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

lsh_wiki_index = None

# Predicate tokens that are too topic-noisy for word-overlap verdicts.
# Articles refuting these claims still mention these exact words heavily.
HIGH_AMBIGUITY_PREDICATES = {
    "nuclear", "bomb", "bomb", "bombs", "weapon", "weapons", "missile", "missiles",
    "wmd", "warhead", "warheads", "nuke", "nukes", "atomic",
    "military", "army", "armed", "attack", "attacks", "war",
    "biological", "chemical", "nerve", "agent",
    # Employment termination: articles discussing whether someone was fired
    # still use these exact words heavily regardless of the answer.
    "fired", "sacked", "dismissed", "ousted", "ousting", "firing", "sacking",
    "terminated", "termination", "removed", "resignation", "resigned",
    "replaced", "replacing", "replacement",
}

WEAPON_POSSESSION_TERMS = {
    "nuclear", "bomb", "bombs", "weapon", "weapons", "missile", "missiles",
    "wmd", "warhead", "warheads", "nuke", "nukes", "atomic",
    "biological", "chemical",
}

POSSESSION_VERB_TERMS = {
    "has", "have", "had", "having", "possess", "possesses", "possessed",
    "own", "owns", "owned", "acquire", "acquired", "built", "build",
    "developed", "maintain", "maintains", "stockpile", "stockpiles",
    "stockpiled", "armed", "field", "fields",
}

UNCERTAIN_POSSESSION_TERMS = {
    "alleged", "allegedly", "suspected", "reportedly", "unconfirmed",
    "claim", "claims", "claimed", "accused", "seeking", "seeks", "sought",
    "pursuing", "pursues", "trying", "attempting", "developing",
    "program", "ambition", "aspiration", "capability",
}

# ── Domain-aware source routing ──────────────────────────────────────────────
# Each domain entry defines:
#   trusted_domains : list[str]  — site: whitelist for DuckDuckGo queries
#   min_trust       : float      — minimum authority score to reach the verdict
#   labels          : list[str]  — NLI zero-shot candidate label
#
# Sources are intentionally globally diverse across all domains.
# The "general" entry is the fallback and applies no restriction.
DOMAIN_SOURCE_REGISTRY = {

    "politics": {
        "min_trust": 0.55,
        "labels": ["a claim about politics, government, elections, or legislation"],
        "trusted_domains": [
            # Wire services
            "reuters.com", "apnews.com", "afp.com",
            # International broadcasters
            "bbc.com", "bbc.co.uk", "aljazeera.com", "dw.com",
            "france24.com", "rfi.fr", "swissinfo.ch", "abc.net.au", "rnz.co.nz",
            # Western national press
            "nytimes.com", "washingtonpost.com", "wsj.com",
            "theguardian.com", "economist.com", "ft.com",
            "bloomberg.com", "politico.com", "thehill.com",
            # Asia-Pacific
            "scmp.com", "straitstimes.com", "thehindu.com", "ndtv.com",
            "dawn.com", "bangkokpost.com", "japantimes.co.jp", "koreatimes.co.kr",
            # Middle East & Africa
            "haaretz.com", "egyptindependent.com", "dailymaverick.co.za",
            "thecable.ng", "monitor.co.ug",
            # Latin America
            "mercopress.com", "batimes.com.ar",
            # Official / intergovernmental
            "congress.gov", "senate.gov", "house.gov",
            "whitehouse.gov", "state.gov", "defense.gov", "supremecourt.gov",
            "parliament.uk", "gov.uk", "assemblee-nationale.fr", "bundestag.de",
            "un.org", "nato.int", "europarl.europa.eu",
            # Fact-checkers
            "factcheck.org", "politifact.com", "snopes.com", "fullfact.org",
            "africacheck.org", "chequeado.com", "boomlive.in",
            # Reference
            "wikipedia.org",
        ],
    },

    "science": {
        "min_trust": 0.55,
        "labels": ["a claim about science, physics, chemistry, biology, astronomy, or research"],
        "trusted_domains": [
            # Journals / preprints
            "nature.com", "science.org", "sciencemag.org", "cell.com",
            "thelancet.com", "nejm.org", "pnas.org",
            "pubmed.ncbi.nlm.nih.gov", "arxiv.org", "biorxiv.org", "medrxiv.org",
            # Institutions
            "nasa.gov", "esa.int", "cern.ch", "nih.gov", "nsf.gov",
            "who.int", "noaa.gov", "usgs.gov",
            # Quality science journalism
            "scientificamerican.com", "newscientist.com", "phys.org",
            "sciencedaily.com", "theconversation.com", "quantamagazine.org",
            "wikipedia.org", "nobelprize.org", "britannica.com",
        ],
    },

    "health": {
        "min_trust": 0.55,
        "labels": ["a claim about health, medicine, disease, vaccines, drugs, or public health"],
        "trusted_domains": [
            # Authoritative health bodies
            "who.int", "cdc.gov", "nih.gov", "nhs.uk",
            "ecdc.europa.eu", "paho.org",
            # Medical journals
            "nejm.org", "thelancet.com", "bmj.com", "jamanetwork.com",
            "pubmed.ncbi.nlm.nih.gov", "mayoclinic.org", "clevelandclinic.org",
            # Health journalism
            "statnews.com", "healthline.com", "medicalnewstoday.com",
            "reuters.com", "apnews.com", "bbc.com",
            # Fact-checkers with health desks
            "snopes.com", "factcheck.org", "fullfact.org",
            "africacheck.org", "boomlive.in", "wikipedia.org",
        ],
    },

    "finance": {
        "min_trust": 0.50,
        "labels": ["a claim about finance, economics, stock markets, banking, cryptocurrency, or trade"],
        "trusted_domains": [
            # Finance wire / press
            "reuters.com", "apnews.com", "bloomberg.com",
            "ft.com", "wsj.com", "economist.com",
            "cnbc.com", "marketwatch.com", "forbes.com",
            # Institutions
            "imf.org", "worldbank.org", "bis.org",
            "federalreserve.gov", "ecb.europa.eu", "bankofengland.co.uk",
            "sec.gov", "oecd.org",
            # Data / reference
            "investopedia.com", "wikipedia.org",
        ],
    },

    "law": {
        "min_trust": 0.55,
        "labels": ["a claim about law, legal rulings, courts, crimes, or justice"],
        "trusted_domains": [
            # Official court / legal sources
            "supremecourt.gov", "courtlistener.com", "justia.com",
            "bailii.org",           # British and Irish case law
            "echr.coe.int",         # European Court of Human Rights
            "icj-cij.org",          # International Court of Justice
            "icc-cpi.int",          # International Criminal Court
            # Law journalism
            "law360.com", "thehill.com", "reuters.com", "apnews.com",
            "theguardian.com", "bbc.com",
            # Reference
            "law.cornell.edu", "wikipedia.org",
        ],
    },

    "sports": {
        "min_trust": 0.45,
        "labels": ["a claim about sports, athletes, tournaments, scores, or championships"],
        "trusted_domains": [
            # Governing bodies
            "fifa.com", "uefa.com", "olympics.com", "fiba.basketball",
            "atptennis.com", "wtatennis.com", "formula1.com",
            "nba.com", "nfl.com", "mlb.com", "nhl.com",
            "icc-cricket.com", "worldathletics.org",
            # Sports journalism
            "espn.com", "bbc.com", "skysports.com", "goal.com",
            "theathletic.com", "sportingnews.com",
            "cricinfo.com",         # Cricket
            "marca.com",            # Spain
            "lequipe.fr",           # France
            "gazzetta.it",          # Italy
            "wikipedia.org",
        ],
    },

    "history": {
        "min_trust": 0.38,
        "labels": ["a claim about historical events, past civilisations, or things that happened in the past"],
        "trusted_domains": [
            # Encyclopaedic / academic
            "wikipedia.org", "britannica.com", "history.com",
            "jstor.org", "archive.org",
            # Museums / national archives
            "loc.gov",              # US Library of Congress
            "nationalarchives.gov.uk",
            "si.edu",               # Smithsonian
            "europeana.eu",
            # Reference press
            "reuters.com", "apnews.com", "bbc.com", "theguardian.com", "nobelprize.org", "britannica.com",
        ],
    },

    "general": {
        "min_trust": 0.0,           # no floor — any source admitted
        "labels": ["a general claim that does not fit a specific category"],
        "trusted_domains": [],      # no site: filter applied
    },
}

# Ordered list of classifiable domains (general is the implicit fallback).
_CLASSIFIABLE_DOMAINS = [
    "politics", "science", "health", "finance", "law", "sports", "history",
]

# Keyword sets used for fast domain classification.
# Each token in the claim is matched against these sets.
# Plurals, inflected forms, and common abbreviations are listed explicitly
# because the tokenizer does not stem.
_DOMAIN_KEYWORDS = {
    "politics": {
        "president", "presidents", "presidential",
        "prime", "minister", "ministers",
        "senator", "senators", "senate",
        "congress", "congressional", "congressman", "congresswoman",
        "parliament", "parliamentary", "parliamentarian",
        "governor", "mayors", "mayor",
        "elect", "elected", "election", "elections", "electoral",
        "impeach", "impeached", "impeaches", "impeachment",
        "legislation", "legislator", "legislative",
        "veto", "vetoed", "vetoes",
        "treaty", "treaties",
        "executive", "cabinet",
        "secretary", "secretaries",
        "appointed", "appoints", "appointment",
        "confirmed", "confirmation",
        "resign", "resigned", "resigns", "resignation",
        "fired", "sacked", "dismissed",
        "vote", "voted", "votes", "voting", "voter",
        "policy", "policies", "administration",
        "democrat", "democrats", "democratic",
        "republican", "republicans",
        "liberal", "liberals", "conservative", "conservatives",
        "party", "parties",
        "sanction", "sanctions", "sanctioned",
        "tariff", "tariffs",
        "military", "troops", "deployed", "invasion",
        "nato", "trump", "biden", "obama",
        "clinton", "harris", "whitehouse", "pentagon",
    },
    "science": {
        "atom", "atoms", "atomic",
        "molecule", "molecules", "molecular",
        "dna", "rna", "gene", "genes", "genetic", "genome",
        "protein", "proteins",
        "quantum", "quanta",
        "gravity", "gravitational",
        "relativity",
        "photon", "photons", "electron", "electrons",
        "neutron", "neutrons", "proton", "protons",
        "galaxy", "galaxies", "planet", "planets", "planetary",
        "asteroid", "asteroids", "comet", "comets",
        "nasa", "spacex", "esa",
        "physics", "physicist",
        "chemistry", "chemical", "chemicals",
        "biology", "biological", "biologist",
        "astronomy", "astronomical", "astronomer",
        "evolution", "evolutionary",
        "experiment", "experiments", "laboratory",
        "climate", "emissions", "carbon", "greenhouse",
    },
    "health": {
        "vaccine", "vaccines", "vaccination", "vaccinated",
        "virus", "viruses", "viral",
        "bacteria", "bacterial",
        "infection", "infections", "infected",
        "disease", "diseases",
        "cancer", "cancers", "tumor", "tumors",
        "diabetes", "diabetic",
        "surgery", "surgeries", "surgical",
        "hospital", "hospitals",
        "medicine", "medication", "medications",
        "drug", "drugs",
        "pharmaceutical", "pharmaceuticals",
        "clinical", "trial", "trials",
        "symptom", "symptoms",
        "treatment", "treatments", "therapy",
        "pandemic", "pandemics",
        "epidemic", "epidemics",
        "outbreak", "outbreaks",
        "cdc", "who", "nhs", "nih",
        "covid", "flu", "influenza", "hiv", "aids",
        "mental", "health", "autism",
    },
    "finance": {
        "stock", "stocks",
        "market", "markets",
        "share", "shares", "shareholder",
        "bond", "bonds",
        "currency", "currencies",
        "inflation", "inflationary",
        "gdp",
        "recession", "recessions",
        "bank", "banks", "banking",
        "interest", "rate", "rates",
        "investment", "investments", "investor",
        "crypto", "cryptocurrency",
        "bitcoin", "ethereum",
        "trade", "deficit", "surplus",
        "imf", "worldbank", "fed", "ecb", "treasury",
        "dollar", "dollars", "euro", "euros", "yuan",
        "ipo", "nasdaq", "nyse",
        "debt", "debts",
    },
    "law": {
        "court", "courts",
        "judge", "judges",
        "verdict", "verdicts",
        "sentence", "sentenced", "sentencing",
        "convicted", "conviction", "acquitted", "acquittal",
        "lawsuit", "lawsuits",
        "appeal", "appealed",
        "ruling", "rulings",
        "indicted", "indictment",
        "charged", "charges",
        "trial", "trials",
        "crime", "crimes", "criminal",
        "felony", "misdemeanor",
        "statute", "statutes", "legal", "illegal",
        "constitution", "constitutional",
        "amendment", "amendments",
    },
    "sports": {
        "goal", "goals",
        "score", "scores", "scored",
        "match", "matches",
        "tournament", "tournaments",
        "championship", "championships",
        "league", "leagues",
        "cup", "cups",
        "olympic", "olympics", "olympian",
        "athlete", "athletes", "athletics",
        "player", "players",
        "coach", "coaches",
        "team", "teams",
        "fifa", "uefa", "nba", "nfl", "mlb", "nhl",
        "cricket", "tennis", "football", "soccer",
        "basketball", "baseball", "hockey",
        "medal", "medals",
        "win", "wins", "won", "defeat", "defeated",
        "champion", "champions",
        "formula", "race", "racing",
    },
    "history": {
        "ancient", "medieval",
        "century", "centuries",
        "dynasty", "dynasties",
        "empire", "empires",
        "kingdom", "kingdoms",
        "revolution", "revolutions",
        "battle", "battles",
        "independence",
        "colonialism", "colonial",
        "civilisation", "civilisations", "civilization", "civilizations",
        "founded", "foundation",
        "established", "establishment",
        "prehistoric", "archaeological", "archaeology",
        "historical", "historian",
        "war", "wars",        # only history if no politics keyword also matches
        "bc", "ad",
    },
}

# Per-claim domain cache — avoids re-running classification on the same claim.
_domain_cache: dict = {}


def classify_claim_domain(claim: str) -> str:
    """
    Classify *claim* into a domain key from DOMAIN_SOURCE_REGISTRY.

    Strategy — weighted keyword vote:
      - Each domain accumulates a score equal to the number of its keywords
        present in the claim tokens.
      - The domain with the highest score wins if it has ≥1 match.
        Ties are broken by domain priority order (_CLASSIFIABLE_DOMAINS).
      - If no keyword matches at all, falls back to "general".

    The NLI model is intentionally NOT used here: it was trained on sentence-
    level entailment, not topic classification, and misclassifies short factual
    claims as "history" because past-tense language scores high on its priors.
    Keyword matching is faster, more accurate, and requires no GPU.

    Results are cached per claim text so repeated calls are free.
    """
    if claim in _domain_cache:
        return _domain_cache[claim]

    tokens = set(tokenize(normalize_text(claim)))

    kw_scores = {
        d: len(tokens.intersection(kws))
        for d, kws in _DOMAIN_KEYWORDS.items()
    }
    best_domain = max(_CLASSIFIABLE_DOMAINS, key=lambda d: kw_scores[d])
    best_score = kw_scores[best_domain]
    chosen = best_domain if best_score >= 1 else "general"
    _domain_cache[claim] = chosen
    print(f"[DOMAIN] '{claim[:70]}' \u2192 {chosen} (kw_score={best_score})")
    return chosen


def is_political_claim(claim: str) -> bool:
    """Backward-compatible wrapper — delegates to classify_claim_domain."""
    return classify_claim_domain(claim) == "politics"


# Employment termination verbs that assert someone lost their job.
EMPLOYMENT_TERMINATION_VERBS = {
    "fired", "sacked", "dismissed", "ousted", "removed", "terminated", "resigned",
}

# Phrases indicating the person is still in their role (refutation signal).
EMPLOYMENT_CONTINUATION_PHRASES = [
    "not fired", "not sacked", "not dismissed", "not ousted", "not removed",
    "denied firing", "denied sacking", "denies firing", "denies sacking",
    "no plans to fire", "no plans to sack",
    "still serves", "still serving", "still in office", "still in post",
    "remains in", "remain in", "continues as", "continue as",
]

def extract_relation_target(text: str, relation_pattern: str):
    normalized = normalize_text(text)
    match = re.search(relation_pattern, normalized)
    if not match:
        return []

    raw_target = re.split(r"[,.;:()]", match.group(1), maxsplit=1)[0]
    tokens = re.findall(r"[a-z]+", raw_target)
    target_tokens = []

    for token in tokens:
        if token in {"the", "a", "an"} and not target_tokens:
            continue
        if token in RELATION_BOUNDARY_TOKENS and target_tokens:
            break
        target_tokens.append(token)
        if len(target_tokens) >= 5:
            break

    return target_tokens

def normalize_entity_tokens(tokens):
    return [token for token in tokens if len(token) > 1 and token not in {"the", "official"}]

def expand_equivalent_token_set(tokens):
    expanded = set()
    for token in normalize_entity_tokens(tokens):
        expanded.update(get_equivalent_tokens(token))
    return expanded

def entity_targets_match(left_tokens, right_tokens):
    left = normalize_entity_tokens(left_tokens)
    right = normalize_entity_tokens(right_tokens)
    if not left or not right:
        return False

    if left == right:
        return True

    if left[-1] == right[-1]:
        return True

    if set(left).issubset(set(right)) or set(right).issubset(set(left)):
        return True

    left_equivalents = expand_equivalent_token_set(left)
    right_equivalents = expand_equivalent_token_set(right)
    if left_equivalents and right_equivalents:
        return (
            left_equivalents == right_equivalents or
            left_equivalents.issubset(right_equivalents) or
            right_equivalents.issubset(left_equivalents)
        )

    return False

def get_result_domain(url: str):
    domain = urlparse(url or "").netloc.lower().replace("www.", "")
    parts = [part for part in domain.split(".") if part]
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return domain

# ---------------------------------------------------------------------------
# TLD trust tiers — fallback when a domain is not in the TRUST_SCORES dict.
# TLDs are government/institution-regulated and cannot be spoofed.
# Checked in order from most specific (longest suffix) to least specific.
# Unknown domains that pass none of these get 0.35 (below the 0.40 old default)
# so content farms and unknown sites are less likely to reach the verdict.
# ---------------------------------------------------------------------------
_TLD_TRUST_TIERS = (
    (".ac.uk",  0.87),   # UK academic institution
    (".ac.jp",  0.85),   # Japanese academic
    (".ac.in",  0.82),   # Indian academic
    (".gov",    0.92),   # US federal government (can't be purchased privately)
    (".mil",    0.85),   # Military / defence
    (".edu",    0.88),   # Accredited US university
    (".int",    0.82),   # Intergovernmental (who.int, un.org, nato.int)
    (".org",    0.65),   # Non-profit — variable quality, but better than unknown
)


def get_domain_info(url):
    domain = get_result_domain(url)   # e.g. "bbc.com", "ac.uk", "reuters.com"
    name = domain.split('.')[0].capitalize()
    # Fast path: exact match in handcrafted list
    if domain in TRUST_SCORES:
        return name, TRUST_SCORES[domain]
    # Use the full netloc for TLD matching so that 3-part TLDs like ".ac.uk"
    # are correctly detected (get_result_domain only keeps the last 2 parts,
    # which would strip "ox.ac.uk" down to "ac.uk" and miss the ".ac.uk" check).
    full_netloc = urlparse(url or "").netloc.lower().replace("www.", "")
    for tld, score in _TLD_TRUST_TIERS:
        if full_netloc.endswith(tld):
            return name, score
    # Unknown domain: use 0.35 (lower than the old 0.40 flat default)
    return name, 0.35


TIME_SENSITIVE_TERMS = {"current", "currently", "today", "now", "latest", "recent", "recently"}

# Matches present-perfect tense: "has impeached", "have been fired", "has been sacked"
_PRESENT_PERFECT_RE = re.compile(
    r"\b(has|have)\s+(?:been\s+)?\w+(?:ed|en)\b",
    re.IGNORECASE,
)

# Matches simple-present state verbs that assert something is true right now
_SIMPLE_PRESENT_STATE_RE = re.compile(
    r"\b(is|are|remains?|continues?|serves?|holds?|leads?|runs?|owns?|controls?|occupies?)\b",
    re.IGNORECASE,
)


def extract_years(text: str):
    return {
        int(year)
        for year in re.findall(r"\b(1[5-9]\d{2}|20\d{2}|2100)\b", normalize_text(text or ""))
    }


def claim_temporal_profile(claim: str) -> dict:
    """
    Analyse the temporal scope of a claim and return:
      - explicit_years  : set of ints — years mentioned in the claim text
      - is_current_state: True when the claim asserts something true *right now*
                          (present/present-perfect tense with no explicit year)
      - reference_year  : the year the claim is asserting about
                          (max explicit year, or current year for is_current_state, or None)

    Examples
    --------
    "US Congress has impeached Trump"         → is_current_state=True,  reference_year=2026
    "Trump was impeached in 2019"             → is_current_state=False, reference_year=2019
    "Obama became president in 2009"          → is_current_state=False, reference_year=2009
    "Elon Musk is the CEO of Tesla"           → is_current_state=True,  reference_year=2026
    """
    explicit_years = extract_years(claim)
    is_present_perfect = bool(_PRESENT_PERFECT_RE.search(claim))
    is_simple_present = bool(_SIMPLE_PRESENT_STATE_RE.search(claim))

    # An explicit year in the claim fixes the temporal scope — present-tense
    # language is just stylistic when a year is provided.
    is_current_state = (is_present_perfect or is_simple_present) and not explicit_years

    if explicit_years:
        reference_year = max(explicit_years)
    elif is_current_state:
        reference_year = datetime.now().year
    else:
        reference_year = None

    return {
        "explicit_years": explicit_years,
        "is_current_state": is_current_state,
        "reference_year": reference_year,
    }


def claim_is_time_sensitive(claim: str):
    claim_text = normalize_text(claim)
    claim_tokens = set(tokenize(claim_text))
    if extract_years(claim_text):
        return True

    phrases = ("current ", "currently", "today", "right now", "as of", "latest", "recent", "this year")
    if any(phrase in claim_text for phrase in phrases) or bool(claim_tokens.intersection(TIME_SENSITIVE_TERMS)):
        return True
    # Present-perfect ("has been impeached") and simple present-state ("is president")
    # assert something true right now — treat as time-sensitive even without explicit keywords.
    return bool(_PRESENT_PERFECT_RE.search(claim) or _SIMPLE_PRESENT_STATE_RE.search(claim))


def calculate_timeliness_score(claim: str, result: dict) -> float:
    combined_text = " ".join(
        part for part in (
            result.get("title", ""),
            result.get("body", ""),
            str(result.get("date", "")),
        )
        if part
    )
    claim_years = extract_years(claim)
    evidence_years = extract_years(combined_text)
    current_year = datetime.now().year
    profile = claim_temporal_profile(claim)

    if claim_years:
        if claim_years.intersection(evidence_years):
            return 1.0
        if evidence_years:
            nearest_gap = min(
                abs(ey - cy)
                for cy in claim_years
                for ey in evidence_years
            )
            return 0.7 if nearest_gap <= 1 else 0.2
        return 0.45

    if profile["is_current_state"]:
        # Claim asserts a present/present-perfect state with no explicit year.
        # Only recent evidence is actually relevant — old articles cannot confirm
        # whether the situation still holds today.
        if any(year >= current_year - 1 for year in evidence_years):
            return 1.0
        if any(year >= current_year - 2 for year in evidence_years):
            return 0.65
        if any(year >= current_year - 4 for year in evidence_years):
            return 0.25  # stale — possible situation changed
        if evidence_years:
            return 0.08  # very old — cannot reliably confirm current state
        return 0.45  # no datable evidence — neutral

    if claim_is_time_sensitive(claim):
        if any(year >= current_year - 1 for year in evidence_years):
            return 1.0
        if any(year >= current_year - 4 for year in evidence_years):
            return 0.75
        if evidence_years:
            return 0.35
        return 0.5

    return 0.6


def has_year_mismatch_refutation(claim: str, evidence: str):
    claim_years = extract_years(claim)
    if not claim_years:
        return False

    evidence_years = extract_years(evidence)
    return bool(evidence_years and claim_years.isdisjoint(evidence_years))


def calculate_relation_match_score(claim: str, evidence_text: str) -> float:
    subject, predicate = extract_subject_and_predicate(claim)
    subject_tokens = tokenize(subject)
    predicate_tokens = tokenize(predicate)
    evidence_tokens = set(tokenize(evidence_text))

    if not evidence_tokens:
        return 0.0

    structured_result, requires_explicit_relation = evaluate_structured_evidence(claim, evidence_text)
    if structured_result is not None:
        verdict = structured_result.get("verdict")
        return 1.0 if verdict in {"SUPPORTS", "REFUTES"} else 0.55

    subject_ratio = 0.0
    if subject_tokens:
        subject_ratio = sum(token in evidence_tokens for token in subject_tokens) / len(subject_tokens)

    predicate_ratio = 0.0
    if predicate_tokens:
        predicate_ratio = sum(matches_equivalent(token, evidence_tokens) for token in predicate_tokens) / len(predicate_tokens)

    relation_score = 0.55 * subject_ratio + 0.45 * predicate_ratio

    if requires_explicit_relation and relation_score < 0.5:
        return relation_score * 0.35

    return min(max(relation_score, 0.0), 1.0)


def calculate_authority_score(source_name: str, base_trust_score: float) -> float:
    historical_rank = source_trust_scores.get(source_name)

    if source_name in source_ranking_graph.graph:
        try:
            return min(max(
                source_ranking_graph.combine_trust_and_pagerank(source_name, base_trust_score),
                0.0
            ), 1.0)
        except Exception:
            pass

    if historical_rank is not None:
        return min(max(0.65 * base_trust_score + 0.35 * historical_rank, 0.0), 1.0)

    return min(max(base_trust_score, 0.0), 1.0)


def update_source_graph_with_evidence(evidence_list: List[dict], verdict: str):
    """
    Update the source ranking graph with evidence from current verification.
    Tracks source co-occurrence and citation patterns.
    
    Args:
        evidence_list: List of evidence dicts
        verdict: Final verdict (TRUE/FALSE/NOT ENOUGH INFO)
    """
    # Add all sources to graph
    for evidence in evidence_list:
        source = evidence.get('source', 'unknown')
        if source not in source_ranking_graph.graph:
            base_trust = source_trust_scores.get(source, 0.5)
            source_ranking_graph.add_source(source, base_trust)
    
    # Add co-occurrence relationships (sources appearing together)
    for i, e1 in enumerate(evidence_list):
        for e2 in evidence_list[i+1:]:
            s1 = e1.get('source', '')
            s2 = e2.get('source', '')
            if s1 and s2 and s1 != s2:
                # Weight based on verdict strength
                weight = 0.5 if verdict != "NOT ENOUGH INFO" else 0.2
                source_ranking_graph.add_co_occurrence(s1, s2, weight=weight)
    
    # Record evidence mentions for importance ranking
    for evidence in evidence_list:
        source = evidence.get('source', '')
        text = evidence.get('text', '')
        if source and text:
            evidence_importance_ranker.add_evidence_mention(text, source)

@lru_cache(maxsize=4096)
def normalize_text(text: str):
    return re.sub(r"\s+", " ", (text or "").lower()).strip()

GLUED_FUNCTION_WORDS = (
    "because", "while", "where", "which", "that", "with", "from", "into",
    "after", "before", "were", "have", "will", "been", "being", "the",
    "and", "not", "are", "was", "has", "had", "for", "but", "or", "of",
    "in", "on", "at", "to", "by", "as", "is", "be", "no", "a"
)
GLUED_CONTENT_WORDS = (
    "thousands", "thousand", "million", "billion", "people", "major",
    "city", "country", "nation", "capital", "currency", "official",
    "champion", "winner", "world", "cup", "football", "soccer", "fifa",
    "uefa", "united", "kingdom", "states", "china", "france", "england",
    "italy", "argentina", "london", "paris", "yuan", "renminbi", "pound"
)
GLUED_CONTENT_WORDS_BY_LENGTH = tuple(sorted(GLUED_CONTENT_WORDS, key=len, reverse=True))
SPACED_SHORT_WORDS = {
    "a s": "as",
    "a t": "at",
    "b e": "be",
    "b y": "by",
    "i n": "in",
    "i s": "is",
    "n o": "no",
    "o f": "of",
    "o n": "on",
    "o r": "or",
    "t o": "to",
}

def starts_known_glued_word(text: str):
    return any(text.startswith(word) for word in GLUED_CONTENT_WORDS)

def starts_glued_phrase_suffix(text: str):
    if starts_known_glued_word(text):
        return True

    for word in GLUED_FUNCTION_WORDS:
        if not text.startswith(word):
            continue
        rest = text[len(word):]
        if rest and (starts_known_glued_word(rest) or starts_glued_phrase_suffix(rest)):
            return True

    return False

def is_valid_glue_boundary(text: str, start: int, index: int, word: str):
    before_len = index - start
    after_start = index + len(word)
    after_len = len(text) - after_start
    prefix = text[start:index]
    suffix = text[after_start:]

    if index == start:
        return after_len >= 3 and starts_glued_phrase_suffix(suffix)

    if before_len < 3:
        return False

    if word == "a":
        return False

    if not (prefix in GLUED_CONTENT_WORDS or starts_known_glued_word(prefix)):
        return False

    if after_len == 0:
        return word == "of" and before_len >= 4

    return starts_glued_phrase_suffix(suffix)

def glue_boundary_score(text: str, start: int, index: int, word: str):
    prefix = text[start:index]
    score = index
    if prefix in GLUED_CONTENT_WORDS:
        score += 100
    elif starts_known_glued_word(prefix):
        score += 30
    if word in {"is", "are", "was", "were", "of", "in", "to"}:
        score += 10
    if len(word) == 1:
        score -= 20
    return score

def split_glued_token(token: str):
    if len(token) < 7 or not token.isalpha():
        return token

    lower = token.lower()
    pieces = []
    position = 0

    while position < len(token):
        candidates = []
        for index in range(position, len(token)):
            for word in GLUED_FUNCTION_WORDS:
                if not lower.startswith(word, index):
                    continue
                if is_valid_glue_boundary(lower, position, index, word):
                    candidates.append((glue_boundary_score(lower, position, index, word), index, word))

        if not candidates:
            pieces.extend(split_known_compound_piece(token[position:]))
            break

        _, index, word = max(candidates)
        if index > position:
            pieces.extend(split_known_compound_piece(token[position:index]))
        pieces.append(token[index:index + len(word)])
        position = index + len(word)

    return " ".join(piece for piece in pieces if piece)

def split_known_compound_piece(piece: str):
    if len(piece) < 8 or not piece.isalpha():
        return [piece] if piece else []

    lower = piece.lower()
    if lower in GLUED_CONTENT_WORDS:
        return [piece]

    pieces = []
    position = 0

    while position < len(piece):
        remaining = lower[position:]
        match = None
        for word in GLUED_CONTENT_WORDS_BY_LENGTH:
            if remaining.startswith(word) and len(word) < len(remaining):
                match = word
                break

        if not match:
            pieces.append(piece[position:])
            break

        pieces.append(piece[position:position + len(match)])
        position += len(match)

    return pieces

def join_spelled_out_words(text: str):
    def join_letter_run(match):
        joined = "".join(match.group(0).split())
        return split_glued_token(joined)

    text = re.sub(r"\b(?:[A-Za-z]\s+){2,}[A-Za-z]\b", join_letter_run, text)
    text = re.sub(
        r"\b(?:[A-Za-z]\s*\.\s*){2,}[A-Za-z]?\b",
        lambda match: split_glued_token(re.sub(r"[^A-Za-z]", "", match.group(0))),
        text
    )
    text = re.sub(r"\b[A-Za-z]{7,}\b", lambda match: split_glued_token(match.group(0)), text)
    return text

def join_spaced_short_words(text: str):
    for spaced, joined in SPACED_SHORT_WORDS.items():
        pattern = r"(?<![A-Za-z])" + r"\s+".join(map(re.escape, spaced.split())) + r"(?![A-Za-z])"
        text = re.sub(pattern, joined, text, flags=re.IGNORECASE)
    return text

@lru_cache(maxsize=4096)
def clean_snippet_text(text: str):
    cleaned = html.unescape(text or "")
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    replacements = {
        "-LRB-": "(",
        "-RRB-": ")",
        "-LSB-": "[",
        "-RSB-": "]",
        "-LCB-": "{",
        "-RCB-": "}",
        "-COLON-": ":",
    }
    for token, replacement in replacements.items():
        cleaned = cleaned.replace(token, replacement)
    cleaned = cleaned.replace("``", '"').replace("''", '"')
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"([a-z])([A-Z])", r"\1 \2", cleaned)
    cleaned = join_spelled_out_words(cleaned)
    cleaned = join_spaced_short_words(cleaned)
    cleaned = re.sub(r"([a-z])([A-Z])", r"\1 \2", cleaned)
    cleaned = re.sub(r"\bFIFAWORLDCUP\b", "FIFA World Cup", cleaned)
    cleaned = re.sub(r"\bUEFAEURO\b", "UEFA Euro", cleaned)
    cleaned = re.sub(r"\b([A-Z]{2,})([A-Z][a-z])", r"\1 \2", cleaned)
    cleaned = re.sub(r"\b(FIFA)(World)(Cup)\b", r"\1 \2 \3", cleaned)
    cleaned = re.sub(r"\b(UEFA)(Euro)\b", r"\1 \2", cleaned)
    cleaned = re.sub(r"\s*-\s*", "-", cleaned)
    cleaned = re.sub(r"\b([A-Za-z]+)\s+'(s|re|ve|ll|d|m|t)\b", r"\1'\2", cleaned)
    cleaned = re.sub(r"\s+/\s+", "/", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?%])", r"\1", cleaned)
    cleaned = re.sub(r"([(\[{])\s+", r"\1", cleaned)
    cleaned = re.sub(r"\s+([)\]}])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned

def get_tfidf_vectorizer():
    if TfidfVectorizer is None:
        return None

    return TfidfVectorizer(
        lowercase=True,
        stop_words=list(STOPWORDS),
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9]+\b"
    )

def calculate_tfidf_similarity(query_text: str, candidate_text: str, corpus_texts=None):
    vectorizer = get_tfidf_vectorizer()
    if vectorizer is None:
        return 0.0

    query = clean_snippet_text(query_text)
    candidate = clean_snippet_text(candidate_text)
    if not query or not candidate:
        return 0.0

    corpus = [query, candidate]
    if corpus_texts:
        corpus.extend(clean_snippet_text(text) for text in corpus_texts if text)

    try:
        matrix = vectorizer.fit_transform(corpus)
        score = sklearn_cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
        return min(max(float(score), 0.0), 1.0)
    except ValueError:
        return 0.0

def build_tfidf_similarity_matrix(texts):
    vectorizer = get_tfidf_vectorizer()
    cleaned_texts = [clean_snippet_text(text) for text in texts]
    if vectorizer is None or len(cleaned_texts) < 2:
        return None

    try:
        matrix = vectorizer.fit_transform(cleaned_texts)
        return sklearn_cosine_similarity(matrix)
    except ValueError:
        return None

@lru_cache(maxsize=4096)
def tokenize(text: str):
    """
    Tokenize text into meaningful tokens.
    Uses SpaCy lemmatization when available for better token matching.
    Falls back to regex-based tokenization.
    """
    # Try SpaCy-enhanced tokenization with lemmatization
    if spacy_nlp.is_spacy_available():
        try:
            lemmatized = spacy_nlp.get_lemmatized_tokens(text)
            if lemmatized:
                return lemmatized
        except Exception:
            pass  # Fall through to basic tokenization
    
    # Fallback: basic regex tokenization
    return [
        token for token in re.findall(r"[a-z0-9]+", normalize_text(text))
        if len(token) > 2 and token not in STOPWORDS
    ]

# Negation/auxiliary constructs that get absorbed into the subject group when
# the action-verb pattern matches a negated claim like "X did not win Y".
# These are stripped from the end of the extracted subject and re-attached to
# the front of the predicate so that wiki page IDs and search queries stay clean.
_NEGATION_SUFFIX_RE = re.compile(
    r'\s+\b(did\s+not|didn\'t|does\s+not|doesn\'t|do\s+not|don\'t'
    r'|will\s+not|would\s+not|wouldn\'t|could\s+not|couldn\'t'
    r'|should\s+not|shouldn\'t|cannot|can\'t|may\s+not|might\s+not|never)$',
    re.IGNORECASE
)

# Detects negation in the *raw* (pre-tokenization) predicate string.
# SpaCy's en_core_web_sm treats "not" as a stop word and strips it during
# tokenize(), so predicate_tokens loses polarity.  This regex is applied to the
# raw predicate so that heuristic_evaluate_evidence knows the claim's polarity.
_PREDICATE_NEG_RE = re.compile(
    r'\b(?:not|never|no|neither|nor|without|cannot|can\'t|won\'t|wouldn\'t'
    r'|couldn\'t|shouldn\'t|doesn\'t|don\'t|didn\'t|wasn\'t|weren\'t'
    r'|hasn\'t|haven\'t|hadn\'t)\b',
    re.IGNORECASE
)

# Semantic failure/exclusion verbs that assert a NEGATIVE outcome without using
# an explicit negation word.  E.g. "failed to qualify", "missed the World Cup",
# "was eliminated", "knocked out" — all mean the subject did NOT achieve the goal.
_FAILURE_PRED_RE = re.compile(
    r'\bfail(?:ed|s|ing)?\s+to\b'
    r'|\bmiss(?:ed|es|ing)?\s+(?:out\s+(?:on\s+)?)?(?:the\s+)?(?:world\s+cup|qualif|tournament|final|wc)\b'
    r'|\beliminated?\b'
    r'|\bknocked?\s+out\b'
    r'|\bnot\s+qualif\w*\b',
    re.IGNORECASE
)

def _claim_is_negative(predicate: str) -> bool:
    """Return True if the raw predicate asserts a negative/failure outcome."""
    return bool(_PREDICATE_NEG_RE.search(predicate) or _FAILURE_PRED_RE.search(predicate))


# Reframe table: (pattern, positive_replacement, negative_replacement)
# Used by _nli_reframe_negated_claim() to convert "Italy failed to qualify…"
# into a clean positive/negative pair ("Italy qualified…" / "Italy did not
# qualify…") so the NLI model never has to reason about compound negation.
_NLI_NEGATION_REFRAMES = [
    (re.compile(r'\bfailed\s+to\s+qualify\b', re.I),  'qualified',       'did not qualify'),
    (re.compile(r'\bfailed\s+to\s+win\b',      re.I),  'won',             'did not win'),
    (re.compile(r'\bfailed\s+to\s+advance\b',  re.I),  'advanced',        'did not advance'),
    (re.compile(r'\bfailed\s+to\s+make\b',     re.I),  'made it to',      'did not make it to'),
    (re.compile(r'\bfailed\s+to\s+reach\b',    re.I),  'reached',         'did not reach'),
    (re.compile(r"\bdid\s+not\s+qualify\b",    re.I),  'qualified',       'did not qualify'),
    (re.compile(r"\bdidn'?t\s+qualify\b",      re.I),  'qualified',       'did not qualify'),
    (re.compile(r'\bnot\s+qualif\w+\b',        re.I),  'qualified',       'did not qualify'),
    (re.compile(r'\bwas\s+eliminated\b',        re.I),  'was not eliminated', 'was eliminated'),
    (re.compile(r'\bwere\s+eliminated\b',       re.I),  'were not eliminated', 'were eliminated'),
    (re.compile(r'\bknocked?\s+out\b',          re.I),  'advanced past',   'was knocked out'),
    (re.compile(r'\bmissed\s+out\b',            re.I),  'qualified for',   'missed out on'),
]


def _nli_reframe_negated_claim(claim: str):
    """
    For negated/failure claims, return (positive_opposite, negative_restatement)
    so the NLI model receives a clean positive/negative hypothesis pair.

    positive_opposite    — the OPPOSITE of the claim  (Italy qualified…)
    negative_restatement — the claim restated cleanly  (Italy did not qualify…)

    The NLI entailment signal is then interpreted with flipped polarity:
      evidence entails positive_opposite  → original claim is REFUTED
      evidence entails negative_restatement → original claim is SUPPORTED

    Returns None when no reframe pattern matches (non-negated claim).
    """
    if not _claim_is_negative(claim):
        return None
    for pattern, pos_repl, neg_repl in _NLI_NEGATION_REFRAMES:
        if pattern.search(claim):
            positive = pattern.sub(pos_repl, claim, count=1)
            negative = pattern.sub(neg_repl, claim, count=1)
            return positive, negative
    return None

def extract_subject_and_predicate(claim: str):
    lowered = normalize_text(claim)
    
    # Existing linking verb separators
    for separator in (" is ", " are ", " was ", " were ", " has ", " have "):
        if separator in lowered:
            subject, predicate = lowered.split(separator, 1)
            return subject.strip(), predicate.strip()
    
    # NEW: Handle action verbs — split on first verb-like token
    action_verb_pattern = r'^(\w[\w\s]*?)\s+(qualif\w+|won|win|beat|lost|scored|reached|advanced|failed|joined|left|signed)\s+(.+)$'
    match = re.match(action_verb_pattern, lowered)
    if match:
        subject_raw = match.group(1).strip()
        # Strip any trailing negation/auxiliary that was absorbed by the lazy group
        # e.g. "albert einstein did not" → subject="albert einstein", negation="did not"
        neg_match = _NEGATION_SUFFIX_RE.search(subject_raw)
        if neg_match:
            negation = neg_match.group(0).strip()
            subject_raw = subject_raw[:neg_match.start()].strip()
            predicate_full = negation + " " + match.group(2) + " " + match.group(3)
        else:
            predicate_full = match.group(2) + " " + match.group(3)
        return subject_raw, predicate_full.strip()
    
    # Fallback: treat first word as subject, rest as predicate
    tokens = lowered.split(" ", 1)
    return tokens[0], tokens[1] if len(tokens) > 1 else ""

def matches_equivalent(token: str, evidence_tokens):
    if token in evidence_tokens:
        return True
    for option in TOKEN_EQUIVALENTS.get(token, {token}):
        if option in evidence_tokens:
            return True
    return False

def get_equivalent_tokens(token: str):
    return TOKEN_EQUIVALENTS.get(token, {token})

def has_negated_predicate(predicate_tokens, evidence: str):
    words = re.findall(r"[a-z0-9]+", normalize_text(evidence))
    if not words or not predicate_tokens:
        return False

    if spacy_nlp.is_spacy_available():
        try:
            expanded_terms = set()
            for token in predicate_tokens:
                expanded_terms.add(token)
                expanded_terms.update(get_equivalent_tokens(token))
            expanded_terms.update(spacy_nlp.get_lemmatized_tokens(" ".join(expanded_terms)))
            if spacy_nlp.phrase_is_negated(evidence, list(expanded_terms)):
                return True
        except Exception:
            pass

    for index, word in enumerate(words):
        if word not in NEGATION_TERMS:
            continue

        window = words[index + 1:index + 6]
        if any(
            any(option in window for option in get_equivalent_tokens(token)) or token in window
            for token in predicate_tokens
        ):
            return True

    return False

def build_subject_pattern(subject_tokens):
    escaped = [re.escape(token) for token in subject_tokens if token]
    if not escaped:
        return ""
    return r"\b" + r"\s+".join(escaped) + r"\b"

def extract_capital_target(text: str):
    return extract_relation_target(text, r"\bcapital(?:\s+city)?\s+of\s+([a-z][a-z\s'-]{1,80})")

def extract_currency_target(text: str):
    return extract_relation_target(text, r"\bcurrenc(?:y|ies)\s+of\s+([a-z][a-z\s'-]{1,80})")

def has_capital_refutation(subject_tokens, predicate: str, evidence: str):
    if "capital" not in tokenize(predicate):
        return False

    claim_target = extract_capital_target(predicate)
    evidence_target = extract_capital_target(evidence)

    if not claim_target or not evidence_target:
        return False

    return not entity_targets_match(claim_target, evidence_target)

def clean_relation_text(text: str, split_aliases: bool = True):
    text = clean_snippet_text(text)
    text = re.sub(r"\([^)]*\)", " ", text)
    split_pattern = (
        r"[,.;:]|\b(?:also known as|known as|commonly known as|called|or|and)\b"
        if split_aliases else
        r"[,.;:]|\b(?:also known as|known as|commonly known as|called)\b"
    )
    text = re.split(split_pattern, text, maxsplit=1, flags=re.IGNORECASE)[0]
    return text.strip()

def extract_official_currency_statements(evidence: str):
    text = normalize_text(evidence)
    patterns = (
        (r"\b(?:currently\s+)?(?:the\s+)?([a-z][a-z\s'-]{1,60}?)(?:\s+\([^)]+\))?(?:\s*,\s*(?:also known as|known as|commonly known as|called)\s+[a-z][a-z\s'-]{1,60})?\s+is\s+the\s+official\s+currency\s+of\s+([a-z][a-z\s'-]{1,80})", "currency_first"),
        (r"\b(?:currently\s+)?(?:the\s+)?([a-z][a-z\s'-]{1,60}?)(?:\s+\([^)]+\))?(?:\s*,\s*(?:also known as|known as|commonly known as|called)\s+[a-z][a-z\s'-]{1,60})?\s+is\s+the\s+currency\s+of\s+([a-z][a-z\s'-]{1,80})", "currency_first"),
        (r"\bthe\s+official\s+currency\s+of\s+([a-z][a-z\s'-]{1,80})\s+is\s+(?:the\s+)?([a-z][a-z\s'-]{1,60})", "country_first"),
        (r"\bthe\s+currency\s+of\s+([a-z][a-z\s'-]{1,80})\s+is\s+(?:the\s+)?([a-z][a-z\s'-]{1,60})", "country_first"),
        (r"\bthe\s+currency\s+in\s+([a-z][a-z\s'-]{1,80})\s+is\s+(?:the\s+)?([a-z][a-z\s'-]{1,60})", "country_first"),
        (r"\bthe\s+currency\s+used\s+in\s+([a-z][a-z\s'-]{1,80})\s+is\s+(?:the\s+)?([a-z][a-z\s'-]{1,60})", "country_first"),
        (r"\b([a-z][a-z\s'-]{1,80})'s\s+official\s+currency\s+is\s+(?:the\s+)?([a-z][a-z\s'-]{1,60})", "country_first"),
        (r"\b([a-z][a-z\s'-]{1,80})'s\s+currency\s+is\s+(?:the\s+)?([a-z][a-z\s'-]{1,60})", "country_first"),
        (r"\b([a-z][a-z\s'-]{1,80})\s+uses\s+(?:the\s+)?([a-z][a-z\s'-]{1,60})\b", "country_first"),
    )
    statements = []
    for pattern, mode in patterns:
        for match in re.finditer(pattern, text):
            if mode == "currency_first":
                currency_text, country_text = match.group(1), match.group(2)
            else:
                country_text, currency_text = match.group(1), match.group(2)

            currency = tokenize(clean_relation_text(currency_text, split_aliases=True))
            country = tokenize(clean_relation_text(country_text, split_aliases=False))
            if currency and country:
                statements.append((currency, country))
    return statements

def extract_official_currency_statement(evidence: str):
    statements = extract_official_currency_statements(evidence)
    if statements:
        return statements[0]
    return [], []

def has_currency_support_or_refutation(subject_tokens, predicate: str, evidence: str):
    if "currency" not in tokenize(predicate):
        return None

    claim_country = extract_currency_target(predicate)
    if not claim_country:
        return None

    found_country_currency = False
    for evidence_currency, evidence_country in extract_official_currency_statements(evidence):
        if not entity_targets_match(claim_country, evidence_country):
            continue

        found_country_currency = True
        if entity_targets_match(subject_tokens, evidence_currency):
            return {"verdict": "SUPPORTS", "confidence": 88}

    if found_country_currency:
        return {"verdict": "REFUTES", "confidence": 88}

    # ── Knowledge-base fallback ──────────────────────────────────────────────
    # If the evidence snippet does not contain any explicit "X is the currency
    # of Y" sentence, fall back to COUNTRY_CURRENCY_MAP — a curated lookup of
    # official currencies.  This handles cases like "Pound is the currency of
    # China" where the DuckDuckGo snippet may say "China uses yuan" in ways
    # that don't match the regex patterns above.
    claim_country_key = normalize_text(" ".join(claim_country))
    known_currencies = COUNTRY_CURRENCY_MAP.get(claim_country_key)
    if not known_currencies:
        # Also try individual tokens (handles multi-word keys like "united kingdom")
        for tok in claim_country:
            known_currencies = COUNTRY_CURRENCY_MAP.get(tok)
            if known_currencies:
                break
    if known_currencies:
        subject_set = {t.lower() for t in subject_tokens}
        # Expand via TOKEN_EQUIVALENTS so "sterling" also matches "pound"
        expanded_subject = set()
        for tok in subject_set:
            expanded_subject.update(TOKEN_EQUIVALENTS.get(tok, {tok}))
        if expanded_subject.intersection(known_currencies):
            return {"verdict": "SUPPORTS", "confidence": 82}
        return {"verdict": "REFUTES", "confidence": 82}

    return None

def is_qualification_claim(predicate_tokens):
    return any(token.startswith("qualif") for token in predicate_tokens)

def has_qualification_refutation(subject_tokens, predicate_tokens, evidence: str):
    if not is_qualification_claim(predicate_tokens):
        return False

    text = normalize_text(evidence)
    negative_patterns = (
        r"\bfail(?:ed|s|ing)?\s+to\s+qualif\w*\b",
        r"\bdid\s+not\s+qualif\w*\b",
        r"\bdidn't\s+qualif\w*\b",
        r"\bmiss(?:ed|es|ing)?\s+(?:out\s+on\s+)?qualif\w*\b",
        r"\bmiss(?:ed|es|ing)?(?:\s+\w+){0,4}\s+world\s+cup\b",
        r"\beliminat(?:ed|es|ing)\b",
        r"\bknocked\s+out\b",
    )

    if any(re.search(pattern, text) for pattern in negative_patterns):
        return True

    subject_pattern = build_subject_pattern(subject_tokens)
    qualification_context = re.search(r"\b(world cup|fifa world cup|play-?off|playoff|qualif\w+|finals)\b", text)

    if not subject_pattern or not qualification_context:
        return False

    outcome_patterns = (
        rf"\bbeat\s+{subject_pattern}\b",
        rf"{subject_pattern}\b.*\blost\b",
        rf"{subject_pattern}\b.*\bon penalties\b",
        rf"{subject_pattern}\b.*\bmiss(?:ed|es|ing)?\b",
        rf"{subject_pattern}\b.*\b(?:1-1|2-1|3-1|4-1)\b.*\bpen(?:alty|alties)\b",
    )

    return any(re.search(pattern, text) for pattern in outcome_patterns)

def has_qualification_support(subject_tokens, predicate_tokens, evidence: str):
    if not is_qualification_claim(predicate_tokens):
        return False

    text = normalize_text(evidence)
    subject_pattern = build_subject_pattern(subject_tokens)
    if not subject_pattern:
        return False

    support_patterns = (
        rf"{subject_pattern}\b.*\bqualif(?:y|ied|ies|ying)\b",
        rf"{subject_pattern}\b.*\breach(?:ed|es|ing)?\s+the\s+world\s+cup\s+finals\b",
        rf"{subject_pattern}\b.*\bbook(?:ed|s|ing)?\s+(?:their\s+)?place\b",
        rf"{subject_pattern}\b.*\badvanced?\s+to\s+the\s+world\s+cup\b",
    )
    return any(re.search(pattern, text) for pattern in support_patterns)

def is_winner_relation_token(token: str):
    return token in WINNER_RELATION_TOKENS or token.startswith("champion") or token.startswith("winner")

def extract_competition_event_tokens(predicate_tokens):
    return [
        token for token in predicate_tokens
        if not is_winner_relation_token(token)
    ]

def is_competition_winner_claim(predicate_tokens):
    has_winner_relation = any(is_winner_relation_token(token) for token in predicate_tokens)
    event_tokens = extract_competition_event_tokens(predicate_tokens)
    has_competition_context = any(
        token.isdigit() or token in COMPETITION_CONTEXT_TOKENS
        for token in event_tokens
    )
    return has_winner_relation and has_competition_context

def split_evidence_clauses(evidence: str):
    cleaned = clean_snippet_text(evidence)
    clauses = re.split(r'(?<=[.!?])\s+|[;|\n\r]+|\s+-\s+', cleaned)
    return [clause.strip() for clause in clauses if clause.strip()]

def clause_matches_competition_event(event_tokens, clause: str):
    clause_tokens = set(tokenize(clause))
    if not clause_tokens:
        return False

    numeric_tokens = [token for token in event_tokens if token.isdigit()]
    if numeric_tokens and not all(token in clause_tokens for token in numeric_tokens):
        return False

    context_tokens = [token for token in event_tokens if not token.isdigit()]
    if not context_tokens:
        return bool(numeric_tokens)

    match_count = sum(matches_equivalent(token, clause_tokens) for token in context_tokens)
    required_matches = 1 if len(context_tokens) == 1 else min(2, len(context_tokens))
    return match_count >= required_matches

def normalize_winner_candidate_tokens(candidate: str):
    candidate = re.split(
        r"\b(?:after|before|against|over|versus|vs|in|at|on|for|to|who|which|that)\b",
        normalize_text(candidate),
        maxsplit=1
    )[0]
    tokens = [
        token for token in tokenize(candidate)
        if token not in WINNER_CANDIDATE_STOPWORDS and not token.isdigit()
    ]
    return tokens[-5:]

def extract_winner_candidates_from_clause(clause: str):
    text = normalize_text(clause)
    patterns = (
        r"\b([a-z][a-z0-9\s&.'-]{0,80}?)\s+(?:won|wins|win|claimed|clinched|captured|lifted)\s+(?:the\s+)?",
        r"\b([a-z][a-z0-9\s&.'-]{0,80}?)\s+(?:defeated|beat)\s+[a-z][a-z0-9\s&.'-]{1,80}?\s+to\s+(?:win|claim|capture)\b",
        r"\b([a-z][a-z0-9\s&.'-]{0,80}?)\s+(?:are|were|was|is|became|becomes)\s+(?:the\s+)?(?:current\s+|reigning\s+)?(?:champion|champions|winner|winners)\b",
        r"\b(?:champion|champions|winner|winners)\s+(?:is|are|was|were)\s+([a-z][a-z0-9\s&.'-]{1,80})\b",
        r"\bwon\s+by\s+([a-z][a-z0-9\s&.'-]{1,80})\b",
        r"\b(?:champion|champions|winner|winners)\s*[:,-]\s*([a-z][a-z0-9\s&.'-]{1,80})\b",
        r"\b(?:19|20)\d{2}\s+(?:fifa\s+)?(?:world\s+cup\s+)?(?:champion|winner|champions|winners)?\s*[:,-]?\s*([a-z][a-z0-9\s&.'-]{1,80})\b",
        # host / venue patterns
        r"\b(?:hosted?|hosting|organis(?:ed?|ing)|organiz(?:ed?|ing)|held)\s+(?:by|in)\s+([a-z][a-z0-9\s&.'-]{1,60})\b",
        r"\b([a-z][a-z0-9\s&.'-]{1,60}?)\s+(?:will\s+)?(?:host|hosts|hosted|organise|organize)\s+(?:the\s+)?",
    )

    candidates = []
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            tokens = normalize_winner_candidate_tokens(match.group(1))
            if tokens:
                candidates.append(tokens)
    return candidates

def subject_excluded_from_competition_clause(subject_tokens, clause: str):
    subject_pattern = build_subject_pattern(subject_tokens)
    if not subject_pattern:
        return False

    text = normalize_text(clause)
    exclusion_patterns = (
        rf"{subject_pattern}\b.*\b(?:did\s+not|didn't|failed\s+to|fail\s+to|fails\s+to)\s+qualif\w*\b",
        rf"{subject_pattern}\b.*\bmiss(?:ed|es|ing)?\s+(?:out\s+on\s+)?(?:the\s+)?(?:world\s+cup|finals|tournament)\b",
        rf"{subject_pattern}\b.*\b(?:eliminated|knocked\s+out)\b",
    )
    return any(re.search(pattern, text) for pattern in exclusion_patterns)

def has_competition_winner_support_or_refutation(subject_tokens, predicate_tokens, evidence: str):
    if not is_competition_winner_claim(predicate_tokens):
        return None

    event_tokens = extract_competition_event_tokens(predicate_tokens)
    if not subject_tokens or not event_tokens:
        return None

    found_other_winner = False
    winner_terms = ["win", "won", "winner", "champion", "claim", "claimed", "capture", "captured"]

    for clause in split_evidence_clauses(evidence):
        if not clause_matches_competition_event(event_tokens, clause):
            continue

        if subject_excluded_from_competition_clause(subject_tokens, clause):
            return {"verdict": "REFUTES", "confidence": 88}

        if has_negated_predicate(winner_terms, clause):
            if clause_contains_subject(clause, subject_tokens):
                return {"verdict": "REFUTES", "confidence": 90}
            continue

        for candidate_tokens in extract_winner_candidates_from_clause(clause):
            if entity_targets_match(subject_tokens, candidate_tokens):
                return {"verdict": "SUPPORTS", "confidence": 90}
            found_other_winner = True

    if found_other_winner:
        return {"verdict": "REFUTES", "confidence": 90}

    return None

def detect_region_conflict(predicate_tokens, evidence_tokens):
    # Check for continental-level conflicts
    region_groups = [
        {"asian", "asia", "european", "europe", "african", "africa", "american", "america", "americas", "oceanian", "oceania"}
    ]
    claim_regions = set()
    evidence_regions = set()

    for group in region_groups:
        claim_regions.update(token for token in predicate_tokens if token in group)
        evidence_regions.update(token for token in evidence_tokens if token in group)

    if claim_regions and evidence_regions:
        for claim_region in claim_regions:
            expected = TOKEN_EQUIVALENTS.get(claim_region, {claim_region})
            if not evidence_regions.intersection(expected):
                return True

    # Check for country-level conflicts
    claim_countries = set()
    evidence_countries = set()
    
    for token in predicate_tokens:
        for country_key, country_variants in COUNTRY_EQUIVALENTS.items():
            if token in country_variants:
                claim_countries.add(country_key)
                break
    
    for token in evidence_tokens:
        for country_key, country_variants in COUNTRY_EQUIVALENTS.items():
            if token in country_variants:
                evidence_countries.add(country_key)
                break
    
    # If we found contradictory countries
    if claim_countries and evidence_countries:
        for claim_country in claim_countries:
            claim_variants = COUNTRY_EQUIVALENTS[claim_country]
            # Check if the evidence country is incompatible
            for evid_country in evidence_countries:
                if evid_country not in claim_variants:
                    # Different countries detected - this is a conflict
                    return True
        return False
    
    return False

def country_keys_from_text(text: str):
    normalized = normalize_text(clean_snippet_text(text))
    countries = set()

    for country_key, variants in COUNTRY_EQUIVALENTS.items():
        for variant in sorted(variants, key=len, reverse=True):
            if re.search(rf"\b{re.escape(variant)}\b", normalized):
                countries.add(country_key)
                break

    return countries

def country_key_sets_match(left, right):
    for left_key in left:
        left_variants = COUNTRY_EQUIVALENTS.get(left_key, {left_key})
        for right_key in right:
            right_variants = COUNTRY_EQUIVALENTS.get(right_key, {right_key})
            if left_key == right_key or left_variants.intersection(right_variants):
                return True
    return False

def normalize_region_mentions(regions):
    normalized = set(regions)
    for region, parent in REGION_PARENT.items():
        if region in normalized and parent in normalized:
            normalized.remove(parent)
    return normalized

def region_keys_from_text(text: str):
    normalized = normalize_text(clean_snippet_text(text)).replace("-", " ")
    regions = set()

    for region_key, variants in REGION_EQUIVALENTS.items():
        for variant in sorted(variants, key=len, reverse=True):
            variant_pattern = re.escape(variant).replace(r"\ ", r"\s+")
            if re.search(rf"\b{variant_pattern}\b", normalized):
                regions.add(region_key)
                break

    europe_modifiers = {
        "western": "western europe",
        "west": "western europe",
        "southern": "southern europe",
        "south": "southern europe",
        "northern": "northern europe",
        "north": "northern europe",
        "eastern": "eastern europe",
        "east": "eastern europe",
        "central": "central europe",
    }
    for match in re.finditer(
        r"\b(western|west|southern|south|northern|north|eastern|east|central)(?:\s*,?\s*(?:and|,)\s*(western|west|southern|south|northern|north|eastern|east|central))*\s+europe\b",
        normalized
    ):
        for modifier in europe_modifiers:
            if re.search(rf"\b{modifier}\b", match.group(0)):
                regions.add(europe_modifiers[modifier])

    return normalize_region_mentions(regions)

def region_top_level(region: str):
    while region in REGION_PARENT:
        region = REGION_PARENT[region]
    return region

def region_supports_claim(claim_region: str, evidence_region: str):
    if claim_region == evidence_region:
        return True

    current = evidence_region
    while current in REGION_PARENT:
        current = REGION_PARENT[current]
        if current == claim_region:
            return True

    return False

def region_sets_support(claim_regions, evidence_regions):
    return all(
        any(region_supports_claim(claim_region, evidence_region) for evidence_region in evidence_regions)
        for claim_region in claim_regions
    )

def region_sets_refute(claim_regions, evidence_regions):
    for claim_region in claim_regions:
        for evidence_region in evidence_regions:
            if region_top_level(claim_region) != region_top_level(evidence_region):
                return True
    return False

def has_region_context(text: str):
    tokens = set(tokenize(text))
    return bool(tokens.intersection(REGION_CONTEXT_TOKENS))

def is_geographic_region_claim(predicate: str):
    return bool(region_keys_from_text(predicate) and has_region_context(predicate))

def has_subjectless_region_definition(clause: str):
    normalized = normalize_text(clean_snippet_text(clause))
    return bool(
        re.search(
            r"\b(?:a|an|the)?\s*(?:country|nation|sovereign\s+state|member\s+state)\s+"
            r"(?:in|within|of|located\s+in|situated\s+in|based\s+in)\b",
            normalized
        )
    )

def has_geographic_region_support_or_refutation(subject_tokens, predicate, evidence: str):
    claim_regions = region_keys_from_text(predicate)
    if not claim_regions or not has_region_context(predicate):
        return None

    found_refuting_region = False
    evidence_has_subject = clause_contains_subject(evidence, subject_tokens)
    for clause in split_evidence_clauses(evidence):
        clause_has_subject = clause_contains_subject(clause, subject_tokens)
        if (
            not clause_has_subject and
            not (evidence_has_subject and has_subjectless_region_definition(clause))
        ):
            continue
        if not has_region_context(clause):
            continue

        evidence_regions = region_keys_from_text(clause)
        if not evidence_regions:
            continue

        region_terms = list(claim_regions) + list(evidence_regions)
        if has_negated_predicate(region_terms, clause) and region_sets_support(claim_regions, evidence_regions):
            return {"verdict": "REFUTES", "confidence": 88}

        if region_sets_support(claim_regions, evidence_regions):
            return {"verdict": "SUPPORTS", "confidence": 88}

        if region_sets_refute(claim_regions, evidence_regions):
            found_refuting_region = True

    if found_refuting_region:
        return {"verdict": "REFUTES", "confidence": 86}

    return None

def extract_geographic_target_from_predicate(predicate: str):
    predicate_lower = normalize_text(predicate)
    patterns = (
        r"\b(?:capital|largest\s+city|major\s+city|city|town|village|place|region|state|province|metropolis|municipality)\s+\b(?:of|in|within)\s+([a-z][a-z\s'-]{1,80})",
        r"\b(?:located|situated|based)\s+\bin\s+([a-z][a-z\s'-]{1,80})",
        r"^\s*(?:in|within)\s+([a-z][a-z\s'-]{1,80})",
    )

    for pattern in patterns:
        match = re.search(pattern, predicate_lower)
        if match:
            target = clean_relation_text(match.group(1), split_aliases=False)
            countries = country_keys_from_text(target)
            if countries:
                return countries

    return set()

def is_geographic_location_claim(predicate: str):
    predicate_lower = normalize_text(predicate)
    return bool(
        re.search(r"\b(city|town|village|place|region|state|province|country|capital|metropolis|municipality)\b", predicate_lower)
        or re.search(r"\b(?:located|situated|based)\s+\bin\b", predicate_lower)
        or re.search(r"^\s*(?:in|within)\s+\w", predicate_lower)
    )

def clause_contains_subject(clause: str, subject_tokens):
    clause_tokens = set(tokenize(clause))
    if not clause_tokens or not subject_tokens:
        return False
    return all(token in clause_tokens for token in subject_tokens)

def extract_geographic_targets_from_clause(clause: str):
    normalized = normalize_text(clean_snippet_text(clause))
    patterns = (
        r"\b(?:capital|largest\s+city|major\s+city|city|town|village|metropolis|municipality|place|region|state|province)\s+\b(?:of|in|within)\s+([a-z][a-z\s'-]{1,100})",
        r"\b(?:located|situated|based|lies)\s+\bin\s+([a-z][a-z\s'-]{1,100})",
        r"\b(?:is|are|was|were)\s+(?:located\s+|situated\s+|based\s+)?(?:in|within)\s+([a-z][a-z\s'-]{1,80})",
    )

    targets = []
    for pattern in patterns:
        for match in re.finditer(pattern, normalized):
            target = clean_relation_text(match.group(1), split_aliases=False)
            countries = country_keys_from_text(target)
            if countries:
                targets.append(countries)
    return targets

def has_geographic_location_conflict(subject_tokens, predicate, evidence):
    """
    Evaluate geographic relation claims only when a snippet links the subject
    to an explicit country/location relation.
    """
    if not is_geographic_location_claim(predicate):
        return None

    claimed_locations = extract_geographic_target_from_predicate(predicate)
    if not claimed_locations:
        return None

    found_different_location = False
    for clause in split_evidence_clauses(evidence):
        if not clause_contains_subject(clause, subject_tokens):
            continue

        claim_location_terms = set()
        for location_key in claimed_locations:
            claim_location_terms.add(location_key)
            claim_location_terms.update(COUNTRY_EQUIVALENTS.get(location_key, {location_key}))

        if has_negated_predicate(list(claim_location_terms), clause):
            return {"verdict": "REFUTES", "confidence": 88}

        for evidence_locations in extract_geographic_targets_from_clause(clause):
            if country_key_sets_match(claimed_locations, evidence_locations):
                return {"verdict": "SUPPORTS", "confidence": 88}
            found_different_location = True

    if found_different_location:
        return {"verdict": "REFUTES", "confidence": 90}

    return None

WEAPON_OBJECT_PATTERN = (
    r"(?:nuclear(?:\s+(?:weapon|weapons|bomb|bombs|warhead|warheads|arms|arsenal|stockpile))|"
    r"atomic(?:\s+bombs?)?|wmds?|weapons?|bombs?|warheads?|nukes?|"
    r"chemical(?:\s+weapons?)?|biological(?:\s+weapons?)?)"
)


def normalized_relation_text(text: str):
    return normalize_text(clean_snippet_text(text)).replace("-", " ")


def raw_word_tokens(text: str):
    return re.findall(r"[a-z0-9]+", normalized_relation_text(text))


def has_weapon_possession_topic(text: str):
    normalized = normalized_relation_text(text)
    return (
        bool(re.search(rf"\b{WEAPON_OBJECT_PATTERN}\b", normalized)) or
        bool(re.search(r"\bnuclear\s+weapon\s+states?\b|\bnuclear\s+armed\b", normalized))
    )


def has_possession_verb_text(text: str):
    tokens = set(raw_word_tokens(text))
    return (
        bool(tokens.intersection(POSSESSION_VERB_TERMS)) or
        bool(re.search(r"\barmed\s+with\b|\bnuclear\s+armed\b|\bnuclear\s+weapon\s+states?\b", normalized_relation_text(text)))
    )


def extract_weapon_possession_claim(claim: str):
    text = normalized_relation_text(claim)
    if not has_weapon_possession_topic(text):
        return None

    subject_pattern = r"(?P<subject>[a-z][a-z0-9\s'.-]{0,100}?)"
    object_pattern = rf"(?P<object>[a-z0-9\s'.-]*?{WEAPON_OBJECT_PATTERN}[a-z0-9\s'.-]*)"
    patterns = (
        (rf"^{subject_pattern}\s+(?P<neg>does\s+not|doesn't|do\s+not|don't|did\s+not|didn't|not|never)\s+"
         rf"(?P<verb>have|has|possess|possesses|own|owns|maintain|maintains|stockpile|stockpiles|field|fields)\s+{object_pattern}\b", False),
        (rf"^{subject_pattern}\s+(?P<verb>has|have|had)\s+(?P<neg>no)\s+{object_pattern}\b", False),
        (rf"^{subject_pattern}\s+(?P<verb>lacks|lack|lacked)\s+{object_pattern}\b", False),
        (rf"^{subject_pattern}\s+(?:is|are|was|were)\s+(?P<neg>not)\s+"
         rf"(?:(?:one|member)\s+of\s+(?:the\s+)?)?(?:a\s+)?nuclear\s+weapon\s+states?\b", False),
        (rf"^{subject_pattern}\s+(?:is|are|was|were)\s+(?P<neg>not)\s+nuclear\s+armed\b", False),
        (rf"^{subject_pattern}\s+(?P<verb>has|have|had|possess|possesses|possessed|own|owns|owned|"
         rf"acquire|acquired|built|build|developed|maintain|maintains|stockpile|stockpiles|"
         rf"stockpiled|field|fields)\s+{object_pattern}\b", True),
        (rf"^{subject_pattern}\s+(?:is|are|was|were)\s+(?:(?:one|member)\s+of\s+(?:the\s+)?)?"
         rf"(?:a\s+)?(?:declared\s+|recognized\s+|confirmed\s+)?"
         rf"nuclear\s+weapon\s+states?\b", True),
        (rf"^{subject_pattern}\s+(?:is|are|was|were)\s+nuclear\s+armed\b", True),
        (rf"^{subject_pattern}\s+(?:is|are|was|were)\s+armed\s+with\s+{object_pattern}\b", True),
    )

    for pattern, possession_value in patterns:
        match = re.search(pattern, text)
        if not match:
            continue

        subject = clean_relation_text(match.group("subject"), split_aliases=False)
        subject_tokens = tokenize(subject)
        if subject_tokens:
            return {
                "subject": subject,
                "subject_tokens": subject_tokens,
                "possession": possession_value,
            }

    if has_possession_verb_text(text):
        subject, _ = extract_subject_and_predicate(claim)
        subject_tokens = tokenize(subject)
        if subject_tokens:
            return {
                "subject": subject,
                "subject_tokens": subject_tokens,
                "possession": not has_negated_predicate(list(WEAPON_POSSESSION_TERMS), claim),
            }

    return None


def is_weapon_possession_claim(claim: str, predicate_tokens):
    if extract_weapon_possession_claim(claim) is not None:
        return True

    claim_tokens = set(raw_word_tokens(claim))
    return (
        has_weapon_possession_topic(claim) and
        (
            bool(claim_tokens.intersection(POSSESSION_VERB_TERMS)) or
            bool(set(predicate_tokens).intersection(POSSESSION_VERB_TERMS))
        )
    )


def evidence_refers_to_subject(text: str, subject: str, subject_tokens):
    if clause_contains_subject(text, subject_tokens):
        return True

    normalized_text = normalized_relation_text(text)
    normalized_subject = normalized_relation_text(subject)
    if normalized_subject and re.search(rf"\b{re.escape(normalized_subject)}\b", normalized_text):
        return True

    subject_countries = country_keys_from_text(subject)
    evidence_countries = country_keys_from_text(text)
    return bool(subject_countries and country_key_sets_match(subject_countries, evidence_countries))


def has_uncertain_possession_context(clause: str):
    tokens = set(raw_word_tokens(clause))
    normalized = normalized_relation_text(clause)
    return (
        bool(tokens.intersection(UNCERTAIN_POSSESSION_TERMS)) or
        bool(re.search(r"\b(?:not\s+known\s+to|no\s+evidence\s+that|believed\s+to|thought\s+to)\b", normalized))
    )


def evidence_possession_polarity(clause: str):
    normalized = normalized_relation_text(clause)
    if not has_weapon_possession_topic(normalized):
        return None

    absence_patterns = (
        rf"\b(?:does|do|did)\s+not\s+(?:currently\s+)?(?:have|possess|own|maintain|stockpile|field)\b.*\b{WEAPON_OBJECT_PATTERN}\b",
        rf"\b(?:doesn't|don't|didn't)\s+(?:currently\s+)?(?:have|possess|own|maintain|stockpile|field)\b.*\b{WEAPON_OBJECT_PATTERN}\b",
        rf"\b(?:has|have|had)\s+no\b.*\b{WEAPON_OBJECT_PATTERN}\b",
        rf"\b(?:lacks|lack|lacked)\b.*\b{WEAPON_OBJECT_PATTERN}\b",
        rf"\bwithout\b.*\b{WEAPON_OBJECT_PATTERN}\b",
        r"\bnot\s+(?:(?:one|member)\s+of\s+(?:the\s+)?)?(?:a\s+)?nuclear\s+weapon\s+states?\b",
        r"\bnot\s+nuclear\s+armed\b",
        rf"\bno\s+(?:known\s+|declared\s+|confirmed\s+)?{WEAPON_OBJECT_PATTERN}\b",
    )
    if any(re.search(pattern, normalized) for pattern in absence_patterns):
        return False

    if has_uncertain_possession_context(normalized):
        return None

    possession_patterns = (
        rf"\b(?:has|have|had|possesses|possess|possessed|owns|own|owned|maintains|maintain|"
        rf"stockpiles|stockpile|stockpiled|field|fields|acquired|built|developed)\b.*\b{WEAPON_OBJECT_PATTERN}\b",
        r"\b(?:is|are|was|were)\s+(?:(?:one|member)\s+of\s+(?:the\s+)?)?(?:a\s+)?(?:declared\s+|recognized\s+|confirmed\s+)?nuclear\s+weapon\s+states?\b",
        r"\b(?:is|are|was|were)\s+nuclear\s+armed\b",
        rf"\barmed\s+with\b.*\b{WEAPON_OBJECT_PATTERN}\b",
    )
    if any(re.search(pattern, normalized) for pattern in possession_patterns):
        return True

    return None


def is_employment_termination_claim(predicate_tokens: list) -> bool:
    """Return True when the claim predicate asserts a person was fired/sacked/etc."""
    return bool(set(predicate_tokens) & EMPLOYMENT_TERMINATION_VERBS)


def has_employment_termination_support_or_refutation(subject_tokens: list, predicate_tokens: list, evidence: str):
    """
    Explicitly check whether the evidence confirms or denies an employment-
    termination claim (fired / sacked / dismissed / ousted / removed).

    Returns a verdict dict or None (hand off to LLM).
    """
    text = normalize_text(evidence)
    if not subject_tokens:
        return None

    subject_pattern = build_subject_pattern(subject_tokens)
    if not subject_pattern or not re.search(subject_pattern, text):
        return None

    # --- Refutation signals ---
    for phrase in EMPLOYMENT_CONTINUATION_PHRASES:
        if (re.search(rf"{subject_pattern}.{{0,120}}{re.escape(phrase)}", text) or
                re.search(rf"{re.escape(phrase)}.{{0,120}}{subject_pattern}", text)):
            return {"verdict": "REFUTES", "confidence": 88}

    # Generic negation within 60 chars before any termination verb
    verbs_pattern = r"\b(" + "|".join(re.escape(v) for v in EMPLOYMENT_TERMINATION_VERBS) + r")\b"
    negation_pattern = rf"\b(?:not|never|no|hasn't|haven't|wasn't|weren't|didn't|won't)\b.{{0,60}}{verbs_pattern}"
    if re.search(negation_pattern, text):
        return {"verdict": "REFUTES", "confidence": 84}

    # --- Support signals ---
    # Subject mentioned within 80 chars of a termination verb (either order)
    if (re.search(rf"{subject_pattern}.{{0,80}}{verbs_pattern}", text) or
            re.search(rf"{verbs_pattern}.{{0,80}}{subject_pattern}", text)):
        return {"verdict": "SUPPORTS", "confidence": 88}

    # Subject found but no explicit termination confirmation — defer to LLM
    return None


def has_weapon_possession_support_or_refutation(claim: str, evidence: str):
    claim_parts = extract_weapon_possession_claim(claim)
    if claim_parts is None:
        return None

    evidence_mentions_subject = evidence_refers_to_subject(
        evidence,
        claim_parts["subject"],
        claim_parts["subject_tokens"]
    )
    subject_countries = country_keys_from_text(claim_parts["subject"])

    for clause in split_evidence_clauses(evidence):
        clause_has_subject = evidence_refers_to_subject(
            clause,
            claim_parts["subject"],
            claim_parts["subject_tokens"]
        )
        if not clause_has_subject:
            clause_countries = country_keys_from_text(clause)
            if not evidence_mentions_subject:
                continue
            if subject_countries and clause_countries and not country_key_sets_match(subject_countries, clause_countries):
                continue

        possession = evidence_possession_polarity(clause)
        if possession is None:
            continue

        if possession == claim_parts["possession"]:
            return {"verdict": "SUPPORTS", "confidence": 90}
        return {"verdict": "REFUTES", "confidence": 90}

    return None


def evaluate_structured_evidence(claim: str, evidence: str):
    """
    Evaluate relation claims that are easy for generic overlap or an LLM to
    over-accept. The second return value indicates whether this claim type
    requires explicit relation evidence before any SUPPORTS label is allowed.
    """
    subject, predicate = extract_subject_and_predicate(claim)
    subject_tokens = tokenize(subject)
    predicate_tokens = tokenize(predicate)

    currency_relation = has_currency_support_or_refutation(subject_tokens, predicate, evidence)
    if currency_relation is not None:
        return currency_relation, True

    if "currency" in predicate_tokens and extract_currency_target(predicate):
        return None, True

    region_relation = has_geographic_region_support_or_refutation(subject_tokens, predicate, evidence)
    if region_relation is not None:
        return region_relation, True

    if is_geographic_region_claim(predicate):
        return None, True

    geo_conflict = has_geographic_location_conflict(subject_tokens, predicate, evidence)
    if geo_conflict is not None:
        return geo_conflict, True

    if is_geographic_location_claim(predicate) and extract_geographic_target_from_predicate(predicate):
        return None, True

    winner_relation = has_competition_winner_support_or_refutation(subject_tokens, predicate_tokens, evidence)
    if winner_relation is not None:
        return winner_relation, True

    if is_competition_winner_claim(predicate_tokens):
        return None, True

    # Contested geopolitical possession claims (WMDs, nuclear capability, etc.)
    # require explicit confirmed evidence — keyword overlap alone is never sufficient.
    weapon_relation = has_weapon_possession_support_or_refutation(claim, evidence)
    if weapon_relation is not None:
        return weapon_relation, True

    if is_weapon_possession_claim(claim, predicate_tokens):
        return None, True

    # Employment termination claims (fired / sacked / dismissed / ousted / removed):
    # token overlap alone always produces false positives because articles debating
    # whether someone was fired use the exact same words.
    if is_employment_termination_claim(predicate_tokens):
        result = has_employment_termination_support_or_refutation(
            subject_tokens, predicate_tokens, evidence
        )
        if result is not None:
            return result, True
        # No explicit signal found — require LLM evaluation.
        return None, True

    return None, False

def heuristic_evaluate_evidence(claim: str, evidence: str):
    subject, predicate = extract_subject_and_predicate(claim)
    subject_tokens = tokenize(subject)
    predicate_tokens = tokenize(predicate)
    evidence_tokens = set(tokenize(evidence))

    # Detect claim polarity from the raw predicate *before* tokenization.
    # SpaCy treats "not" as a stop word so it disappears from predicate_tokens,
    # causing high overlap with positive evidence to wrongly score as SUPPORTS.
    # Also catches semantic failure verbs like "failed to qualify", "eliminated".
    claim_pred_negated = _claim_is_negative(predicate)

    structured_result, requires_explicit_relation = evaluate_structured_evidence(claim, evidence)
    if structured_result is not None:
        return structured_result
    if requires_explicit_relation:
        return None

    if not subject_tokens or not predicate_tokens:
        return None

    subject_match_count = sum(token in evidence_tokens for token in subject_tokens)
    if subject_match_count < max(1, len(subject_tokens) - 1):
        return None

    predicate_match_count = sum(matches_equivalent(token, evidence_tokens) for token in predicate_tokens)
    predicate_ratio = predicate_match_count / len(predicate_tokens)

    if has_capital_refutation(subject_tokens, predicate, evidence):
        return {"verdict": "REFUTES", "confidence": 88}

    if has_qualification_refutation(subject_tokens, predicate_tokens, evidence):
        # Evidence says subject did NOT qualify.
        # Claim already asserts failure ("failed to qualify") → evidence confirms it → SUPPORTS.
        # Claim asserts success ("qualified") → evidence contradicts it → REFUTES.
        if claim_pred_negated:
            return {"verdict": "SUPPORTS", "confidence": 86}
        return {"verdict": "REFUTES", "confidence": 86}

    if has_qualification_support(subject_tokens, predicate_tokens, evidence):
        # Evidence says subject DID qualify.
        # Claim asserts failure → evidence contradicts it → REFUTES.
        # Claim asserts success → evidence confirms it → SUPPORTS.
        if claim_pred_negated:
            return {"verdict": "REFUTES", "confidence": 84}
        return {"verdict": "SUPPORTS", "confidence": 84}

    if has_year_mismatch_refutation(claim, evidence):
        return {"verdict": "REFUTES", "confidence": 82}

    if has_negated_predicate(predicate_tokens, evidence):
        # Evidence negates the positive predicate.
        # Negated claim + negated evidence = double-negation → claim is supported.
        # Positive claim + negated evidence → claim is refuted.
        if claim_pred_negated:
            return {"verdict": "SUPPORTS", "confidence": 78}
        return {"verdict": "REFUTES", "confidence": 84}

    if predicate_ratio >= 0.6:
        # If the predicate contains high-ambiguity topic words (e.g. "nuclear",
        # "bomb"), articles REFUTING the claim still use those exact words heavily.
        # Skip the heuristic and let the LLM evaluate instead.
        if set(predicate_tokens) & HIGH_AMBIGUITY_PREDICATES:
            return None
        # Claim says "X did NOT do Y" but evidence positively asserts "X did Y"
        # → evidence contradicts the negated claim → REFUTES.
        if claim_pred_negated:
            return {"verdict": "REFUTES", "confidence": 82}
        return {"verdict": "SUPPORTS", "confidence": 82}

    if detect_region_conflict(predicate_tokens, evidence_tokens):
        return {"verdict": "REFUTES", "confidence": 78}

    if re.search(r"\b(not|never|no)\b", normalize_text(evidence)) and predicate_ratio >= 0.34:
        # Evidence itself is negated with decent token overlap.
        # If the claim is also negated, double-negation means evidence aligns.
        if claim_pred_negated:
            return {"verdict": "SUPPORTS", "confidence": 70}
        return {"verdict": "REFUTES", "confidence": 70}

    return None


def build_reference_list(evidence_nodes, limit: int = 5):
    references = []
    for index, node in enumerate(evidence_nodes[:limit], start=1):
        snippet = clean_snippet_text(node.text)
        if len(snippet) > 200:
            snippet = snippet[:197].rstrip() + "..."
        references.append({
            "rank": index,
            "source": node.source,
            "url": node.url,
            "snippet": snippet,
            "status": node.status
        })
    return references

def build_non_llm_deep_dive_summary(claim: str, verdict: str, evidence_nodes):
    if not evidence_nodes:
        return (
            f"No evidence was available to summarize for the claim '{claim}'. "
            "The system therefore could not produce a deeper evidence analysis."
        )

    support_nodes = [node for node in evidence_nodes if node.status == "supports"]
    refute_nodes = [node for node in evidence_nodes if node.status == "refutes"]
    neutral_nodes = [node for node in evidence_nodes if node.status == "neutral"]

    if verdict == "TRUE":
        lead = "The selected evidence overall supports the claim."
        primary_nodes = support_nodes or evidence_nodes
    elif verdict == "FALSE":
        lead = "The selected evidence overall contradicts the claim."
        primary_nodes = refute_nodes or evidence_nodes
    else:
        lead = "The selected evidence does not establish a reliable conclusion."
        primary_nodes = evidence_nodes

    top_nodes = primary_nodes[:2]
    evidence_bits = []
    for node in top_nodes:
        snippet = clean_snippet_text(node.text)
        if len(snippet) > 170:
            snippet = snippet[:167].rstrip() + "..."
        evidence_bits.append(f"{node.source}: {snippet}")

    summary_parts = [lead]
    if evidence_bits:
        summary_parts.append("Key evidence: " + " ".join(evidence_bits))

    if neutral_nodes and verdict == "NOT ENOUGH INFO":
        summary_parts.append(
            f"{len(neutral_nodes)} source(s) were relevant but did not state the fact explicitly enough to support a verdict."
        )

    return " ".join(summary_parts)

def generate_deep_dive_summary(claim: str, verdict: str, evidence_nodes):
    references = build_reference_list(evidence_nodes, limit=5)

    if not evidence_nodes or client is None:
        return {
            "summary": build_non_llm_deep_dive_summary(claim, verdict, evidence_nodes),
            "llm_used": False,
            "references": references
        }

    evidence_lines = []
    for index, node in enumerate(evidence_nodes[:3], start=1):
        snippet = clean_snippet_text(node.text)
        evidence_lines.append(
            f"{index}. [{node.status.upper()}] Source: {node.source}. Snippet: {snippet}"
        )

    prompt = f"""
    You are a critical analyst reviewing a fact-checking result.
    Claim: "{claim}"
    System verdict: "{verdict}"
    Evidence snippets used:
    {chr(10).join(evidence_lines)}

    Write a concise critical summary in 2-3 sentences.
    Requirements:
    - Evaluate whether the snippets actually justify the system verdict. If they do not, say so explicitly.
    - Mention the strongest 1-2 sources by name.
    - Do not invent facts beyond the snippets.
    - If the claim involves contested geopolitical facts (e.g. WMDs, nuclear weapons), apply maximum scrutiny — proximity to the topic is not confirmation.
    - If the verdict is NOT ENOUGH INFO, say what specific evidence is missing.
    - Output plain text only.
    """
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
        LLM_STATUS["available"] = True
        LLM_STATUS["last_error"] = None
        summary = clean_snippet_text(response.choices[0].message.content.strip())
        return {"summary": summary, "llm_used": True, "references": references}
    except Exception as e:
        LLM_STATUS["available"] = False
        LLM_STATUS["last_error"] = f"{type(e).__name__}: {e}"
        return {
            "summary": build_non_llm_deep_dive_summary(claim, verdict, evidence_nodes),
            "llm_used": False,
            "references": references
        }

def build_rule_based_search_query(claim: str):
    subject, predicate = extract_subject_and_predicate(claim)
    predicate_tokens = tokenize(predicate)

    if "currency" in predicate_tokens:
        target_tokens = extract_currency_target(predicate)
        if target_tokens:
            return f"official currency of {' '.join(target_tokens)}"

    if "capital" in predicate_tokens:
        target_tokens = extract_capital_target(predicate)
        if target_tokens:
            return f"capital of {' '.join(target_tokens)}"

    if is_geographic_location_claim(predicate):
        claimed_locations = extract_geographic_target_from_predicate(predicate)
        if subject and claimed_locations:
            return f"{subject} city country location"

    if is_geographic_region_claim(predicate) and subject:
        return f"{subject} geography country continent region"

    if is_competition_winner_claim(predicate_tokens):
        event_tokens = extract_competition_event_tokens(predicate_tokens)
        if event_tokens:
            # Distinguish host/venue claims from winner claims
            HOST_TOKENS = {"host", "hosts", "hosted", "hosting", "organise", "organize",
                           "organised", "organized", "venue", "held"}
            if any(token in HOST_TOKENS for token in predicate_tokens):
                years = extract_years(claim)
                year_str = str(list(years)[0]) if years else ""
                return f"{' '.join(event_tokens)} {year_str} host country".strip()
            return f"{' '.join(event_tokens)} winner"

    # Standalone host/venue claim not tied to a named competition
    HOST_TOKENS = {"host", "hosts", "hosted", "hosting", "organise", "organize",
                   "organised", "organized", "venue", "held"}
    if any(token in HOST_TOKENS for token in predicate_tokens):
        years = extract_years(claim)
        year_str = str(list(years)[0]) if years else ""
        if subject:
            return f"{subject} {year_str} host country venue".strip()

    if claim_is_time_sensitive(claim):
        return f"{claim} {datetime.now().year}"

    # Domain-aware source routing (Option A):
    # Detect the claim's domain via keyword vote + NLI, then restrict the
    # DuckDuckGo query to that domain's trusted source list so that blogs,
    # aggregators, and social media are excluded before anything is retrieved.
    domain = classify_claim_domain(claim)
    entry = DOMAIN_SOURCE_REGISTRY.get(domain, DOMAIN_SOURCE_REGISTRY["general"])
    if entry["trusted_domains"]:
        site_filter = " OR ".join(f"site:{d}" for d in entry["trusted_domains"])
        return f"({site_filter}) {claim}"

    return None

def generate_search_query(claim: str):
    rule_based_query = build_rule_based_search_query(claim)
    if rule_based_query:
        return rule_based_query

    if client is None:
        return claim

    current_date = datetime.now().strftime("%B %Y")
    prompt = f"Transform this claim into a neutral, objective Google search query to find the exact facts: '{claim}'. Date: {current_date}. Output ONLY the search query string, no quotes."
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.strip().replace('"', '')
    except Exception:
        return claim

def fetch_full_text(url: str, timeout: int = 6) -> str | None:
    """
    Download the article at *url* and extract its main text using trafilatura.
    Returns None if trafilatura is unavailable, the request fails, or no
    meaningful content could be extracted.
    """
    if _trafilatura is None or not url:
        return None
    try:
        downloaded = _trafilatura.fetch_url(url)
        if not downloaded:
            return None
        return _trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=False,
            no_fallback=False,
        )
    except Exception:
        return None

def search_web(query: str, max_results: int = 10):
    errors = []
    with DDGS() as ddgs:
        try:
            results = ddgs.text(query, max_results=max_results)
            if results:
                return list(results), errors
        except Exception as e:
            error_msg = f"Primary search error: {e}"
            print(error_msg)
            errors.append(error_msg)

        for method_name in ("_text_html", "_text_lite"):
            fallback = getattr(ddgs, method_name, None)
            if not fallback:
                continue
            try:
                results = fallback(query, region="us-en", timelimit=None, max_results=max_results)
                if results:
                    return list(results), errors
            except Exception as e:
                error_msg = f"{method_name} error: {e}"
                print(error_msg)
                errors.append(error_msg)

    return [], errors

def normalize_evidence_evaluation(evaluation):
    if not isinstance(evaluation, dict):
        return None

    verdict = str(evaluation.get("verdict", "")).upper().replace("_", " ").strip()
    if verdict not in EVIDENCE_VERDICTS:
        return None

    try:
        confidence = int(float(evaluation.get("confidence", 0)))
    except (TypeError, ValueError):
        confidence = 0

    return {
        "verdict": verdict,
        "confidence": max(0, min(confidence, 100))
    }

def llm_evaluate_evidence(claim: str, evidence: str):
    if client is None:
        return None

    prompt = f"""
    You are a strict, logical fact-checker. 
    Claim: "{claim}"
    Evidence Snippet: "{evidence}"

    Rules:
    1. SUPPORTS: The Evidence Snippet EXPLICITLY states the claim as a confirmed, verified fact — not alleged, suspected, sought, or under investigation.
    2. REFUTES: The Evidence Snippet EXPLICITLY contains facts or data that contradict the claim.
    3. NOT ENOUGH INFO: The snippet does NOT contain the specific facts needed. Do NOT use outside knowledge.
    4. For claims about possessing weapons, WMDs, nuclear bombs, or military capabilities: "seeking", "pursuing", "alleged", "suspected", or "developing" does NOT count as SUPPORTS. Only explicit confirmed possession counts.
    5. The mere presence of topic words (e.g. "nuclear", "bomb") in an article does NOT mean the claim is supported — the snippet must directly confirm the specific assertion.

    Respond ONLY in valid JSON format: {{"verdict": "SUPPORTS" | "REFUTES" | "NOT ENOUGH INFO", "confidence": 0-100}}
    """
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
        LLM_STATUS["available"] = True
        LLM_STATUS["last_error"] = None
        raw = response.choices[0].message.content.strip()

        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                parsed = None
            normalized = normalize_evidence_evaluation(parsed)
            if normalized:
                return {**normalized, "method": "llm"}

        LLM_STATUS["last_error"] = "Invalid LLM evidence-evaluation response"
        return None
    except Exception as e:
        LLM_STATUS["available"] = False
        LLM_STATUS["last_error"] = f"{type(e).__name__}: {e}"
        return None

def nli_evaluate_evidence(claim: str, evidence: str, evidence_year: int = None):
    """
    Use a local NLI model (cross-encoder/nli-deberta-v3-small) to determine
    whether the evidence SUPPORTS, REFUTES, or is NOT ENOUGH INFO for the claim.

    The model is trained on NLI tasks and natively understands:
    - Tense:     "was fired" vs "could be fired" vs "might be fired"
    - Modality:  "calls for", "demands", "should be", "pressure to"
    - Agent:     who is doing the action vs who is being discussed
    - Negation:  "not fired", "survived calls to be sacked"

    Temporal grounding
    ------------------
    When a claim uses present/present-perfect tense without an explicit year
    (e.g. "US Congress has impeached Trump") we:
      1. Anchor the hypothesis to the current year: "As of 2026, ..."
      2. Annotate old evidence with its publication year so the model sees the gap
      3. Return NOT ENOUGH INFO immediately if the evidence is >3 years stale,
         because old articles cannot confirm what is true *right now*.

    Returns a verdict dict or None if the model is unavailable / low-confidence.
    """
    nli = _get_nli_pipeline()
    if nli is None:
        return None

    evidence_text = (evidence or "").strip()
    claim_text = (claim or "").strip()
    if not evidence_text or not claim_text:
        return None

    try:
        profile = claim_temporal_profile(claim_text)
        reference_year = profile["reference_year"]
        current_year = datetime.now().year

        # ── Temporal early-exit ──────────────────────────────────────────────
        # If the claim asserts a current state but the only available evidence
        # is more than 3 years old, we cannot confirm it still holds today.
        if profile["is_current_state"] and evidence_year is not None:
            if current_year - evidence_year > 3:
                return {
                    "verdict": "NOT ENOUGH INFO",
                    "confidence": 0,
                    "method": "nli_temporal_skip",
                }

        # ── Build temporally-anchored hypotheses ─────────────────────────────
        # For negated/failure claims ("Italy failed to qualify…") the NLI model
        # struggles with compound negation in the hypothesis.  We reframe such
        # claims into a clean positive/negative pair:
        #   positive_hypothesis  = "Italy qualified for the 2026 FIFA World Cup"
        #   negative_hypothesis  = "Italy did not qualify for the 2026 FIFA World Cup"
        # Then labels are interpreted with flipped polarity (see _labels_flipped).
        # For non-negated claims we use the original claim / "it is not the case" form.
        reframe = _nli_reframe_negated_claim(claim_text)
        _labels_flipped = False

        if reframe:
            raw_positive, raw_negative = reframe
            _labels_flipped = True  # positive_hypothesis is OPPOSITE of the claim
            if reference_year:
                positive_hypothesis = f"As of {reference_year}, {raw_positive}"
                negative_hypothesis = f"As of {reference_year}, {raw_negative}"
            else:
                positive_hypothesis = raw_positive
                negative_hypothesis = raw_negative
        else:
            # Standard path: positive_hypothesis = claim itself.
            # Adding "As of YEAR" lets the model reason about tense mismatches.
            if reference_year:
                positive_hypothesis = f"As of {reference_year}, {claim_text}"
                negative_hypothesis = (
                    f"As of {reference_year}, it is not the case that {claim_text.lower()}"
                )
            else:
                positive_hypothesis = claim_text
                negative_hypothesis = f"It is not the case that {claim_text.lower()}"

        # ── Annotate stale evidence with its year ────────────────────────────
        # Prepending "[Reported in YYYY]" makes the temporal gap explicit so the
        # model can discount "As of 2026" claims from 2019 evidence.
        if evidence_year and reference_year and abs(reference_year - evidence_year) >= 2:
            evidence_text = f"[Reported in {evidence_year}] {evidence_text}"

        # ── Zero-shot NLI inference ──────────────────────────────────────────
        # The model receives (premise=evidence, hypothesis=positive_hypothesis).
        # It scores entailment (evidence supports hypothesis) vs contradiction
        # (evidence refutes it) via its MNLI+FEVER+ANLI trained NLI head.
        # We use two mutually-exclusive candidate labels so the softmax forces
        # a clear directional signal; the gap check handles abstention.
        result = nli(
            evidence_text,
            candidate_labels=[positive_hypothesis, negative_hypothesis],
            hypothesis_template="{}",
            multi_label=False,
        )

        # result["labels"] is ordered by score (highest first)
        top_label    = result["labels"][0]
        top_score    = result["scores"][0]
        second_score = result["scores"][1]

        # Abstain if the model cannot confidently choose a direction.
        gap = top_score - second_score
        if gap < 0.15:
            return {"verdict": "NOT ENOUGH INFO", "confidence": 0, "method": "nli"}

        confidence = round(min(97, max(50, top_score * 100)))

        # Determine final verdict, accounting for label-flipping when reframed:
        # _labels_flipped=True  → positive_hypothesis is the OPPOSITE of the claim
        #   evidence entails positive_hypothesis  → claim is REFUTED
        #   evidence entails negative_hypothesis  → claim is SUPPORTED
        # _labels_flipped=False → standard polarity
        #   evidence entails positive_hypothesis  → claim is SUPPORTED
        if top_label == positive_hypothesis:
            verdict = "REFUTES" if _labels_flipped else "SUPPORTS"
        else:
            verdict = "SUPPORTS" if _labels_flipped else "REFUTES"

        return {"verdict": verdict, "confidence": confidence, "method": "nli"}

    except Exception as exc:
        print(f"[NLI] Inference error: {exc}")
        return None


def evaluate_evidence(claim: str, evidence: str, evidence_year: int = None):
    structured_result, requires_explicit_relation = evaluate_structured_evidence(claim, evidence)
    if structured_result is not None:
        # If the claim predicate is negated (e.g. "is NOT the currency of China"),
        # the structured checker evaluated the positive relation and its verdict
        # must be flipped: the claim asserts the OPPOSITE of what the evidence says.
        # e.g. structured says REFUTES ("pound ≠ china's currency") but the claim
        # says "pound is NOT the currency of china" → that is TRUE → SUPPORTS.
        _, _pred = extract_subject_and_predicate(claim)
        if _PREDICATE_NEG_RE.search(_pred):
            _v = structured_result.get("verdict")
            if _v == "SUPPORTS":
                structured_result = {**structured_result, "verdict": "REFUTES"}
            elif _v == "REFUTES":
                structured_result = {**structured_result, "verdict": "SUPPORTS"}
        return {**structured_result, "method": "structured"}

    if requires_explicit_relation:
        # Structured rules found no explicit signal.
        # Use NLI — it understands tense, modality, and agent natively.
        nli_result = nli_evaluate_evidence(claim, evidence, evidence_year=evidence_year)
        if nli_result is not None and nli_result["verdict"] != "NOT ENOUGH INFO":
            return nli_result
        # Fall through to LLM if NLI abstained or is unavailable.
        llm_result = llm_evaluate_evidence(claim, evidence)
        if llm_result is not None:
            return llm_result
        return {"verdict": "NOT ENOUGH INFO", "confidence": 0, "method": "structured"}

    heuristic = heuristic_evaluate_evidence(claim, evidence)

    # NLI is preferred over heuristics for all non-structured claims.
    # DeBERTa natively understands negation, failure verbs ("failed to qualify"),
    # tense, and modality — things regex heuristics routinely misclassify.
    # Run NLI first; only fall back to the heuristic when NLI abstains.
    nli_result = nli_evaluate_evidence(claim, evidence, evidence_year=evidence_year)
    if nli_result is not None and nli_result["verdict"] != "NOT ENOUGH INFO":
        return nli_result

    # NLI abstained (low confidence or model unavailable) — use heuristic.
    if heuristic is not None:
        return {**heuristic, "method": "heuristic"}

    llm_result = llm_evaluate_evidence(claim, evidence)
    if llm_result is not None:
        return llm_result

    return {"verdict": "NOT ENOUGH INFO", "confidence": 0, "method": "heuristic"}

def calculate_relevance_score(claim_tokens, result_text, corpus_texts=None):
    """
    Score how relevant a result is to the claim using lexical overlap plus TF-IDF.
    TF-IDF helps down-weight generic terms that appear across many search results.
    """
    result_tokens = set(tokenize(result_text))
    if not result_tokens or not claim_tokens:
        return 0.0

    claim_text = " ".join(claim_tokens)
    
    # Jaccard Similarity: measures token overlap
    jaccard_score = token_jaccard_similarity(claim_text, result_text, stopwords=STOPWORDS)
    
    # Cosine Similarity: raw token-vector similarity
    cosine_score = cosine_similarity(claim_text, result_text, stopwords=STOPWORDS)
    
    # N-gram Jaccard: captures phrase-level matching
    ngram_score = ngram_jaccard_similarity(claim_text, result_text, n=2)

    # TF-IDF: down-weights common words across all candidate snippets
    tfidf_score = calculate_tfidf_similarity(claim_text, result_text, corpus_texts=corpus_texts)
    
    relevance = (
        0.35 * tfidf_score +
        0.25 * jaccard_score +
        0.25 * cosine_score +
        0.15 * ngram_score
    )
    
    return min(max(relevance, 0.0), 1.0)  # Clamp to [0, 1]

def calculate_source_quality_score(res):
    """Score snippet quality (0-1): prioritize body > title > others."""
    body = res.get('body', '').strip()
    title = res.get('title', '').strip()
    href = res.get('href', '').strip()
    
    if body and len(body) > 50:
        return 1.0  # Good snippet
    elif title and len(title) > 20:
        return 0.6  # Weak snippet
    elif href:
        return 0.2  # Only URL available
    return 0.0  # No content

def calculate_composite_score(trust_score, relevance_score, quality_score, relation_score=0.0, timeliness_score=0.6):
    return (
        trust_score * 0.30 +
        relevance_score * 0.25 +
        quality_score * 0.10 +
        relation_score * 0.25 +
        timeliness_score * 0.10
    )

def get_processed_evidence_text(item):
    return item.get('body') or item.get('title') or item.get('href') or ''

def deduplicate_processed_sources_with_tfidf(processed, tfidf_threshold: float = 0.82):
    if not processed:
        return []

    ranked = sorted(processed, key=lambda item: item['composite_score'], reverse=True)
    texts = [get_processed_evidence_text(item) for item in ranked]
    tfidf_matrix = build_tfidf_similarity_matrix(texts)
    kept_indices = []

    for index, item in enumerate(ranked):
        text = texts[index]
        is_duplicate = False

        for kept_index in kept_indices:
            kept_text = texts[kept_index]
            tfidf_score = (
                float(tfidf_matrix[index][kept_index])
                if tfidf_matrix is not None else
                0.0
            )
            ngram_score = ngram_jaccard_similarity(text, kept_text, n=2)
            token_score = token_jaccard_similarity(text, kept_text, stopwords=STOPWORDS)
            same_domain = item.get("domain") and item.get("domain") == ranked[kept_index].get("domain")

            if (
                tfidf_score >= tfidf_threshold or
                ngram_score >= 0.72 or
                (same_domain and token_score >= 0.55)
            ):
                is_duplicate = True
                break

        if not is_duplicate:
            kept_indices.append(index)

    return [ranked[index] for index in kept_indices]

def select_top_sources(processed, limit: int = 5, claim: str = "", trust_overrides: dict = None):
    ranked = deduplicate_processed_sources_with_tfidf(processed)
    selected = []
    seen_domains = set()
    MIN_DOMAINS = 3
    # Domain-aware trust floor: each domain has a default minimum authority score.
    # trust_overrides (from the request) lets the caller raise or lower it.
    # Values are clamped to [0.0, 1.0] to prevent abuse.
    claim_domain = classify_claim_domain(claim) if claim else "general"
    registry_floor = DOMAIN_SOURCE_REGISTRY.get(claim_domain, DOMAIN_SOURCE_REGISTRY["general"])["min_trust"]
    if trust_overrides and claim_domain in trust_overrides:
        trust_floor = max(0.0, min(1.0, float(trust_overrides[claim_domain])))
    else:
        trust_floor = registry_floor

    # First pass: best result per domain, quality-filtered
    for item in ranked:
        domain = item.get("domain", "")
        if domain and domain in seen_domains:
            continue
        if item["trust_score"] < trust_floor:
            continue
        if item.get('relation_score', 0.0) < 0.16 and item['relevance_score'] < 0.12 and item['trust_score'] < 0.8:
            continue
        selected.append(item)
        if domain:
            seen_domains.add(domain)
        if len(selected) >= limit:
            return selected

    # Second pass: relax quality filter to reach MIN_DOMAINS distinct domains
    # but keep the trust floor — never admit low-trust sources for political claims.
    for item in ranked:
        if item in selected:
            continue
        if item["trust_score"] < trust_floor:
            continue
        if len(seen_domains) >= MIN_DOMAINS and len(selected) >= limit:
            break
        selected.append(item)
        domain = item.get("domain", "")
        if domain:
            seen_domains.add(domain)
        if len(selected) >= limit:
            break

    return selected

def calculate_evidence_weight(res, conf: int):
    # w_i^ret = weighted combination of source quality signals
    retrieval_weight = (
        res.get('authority_score', res['trust_score']) * 0.35 +
        res['relevance_score'] * 0.20 +
        res.get('relation_score', res['relevance_score']) * 0.25 +
        res['quality_score'] * 0.10 +
        res.get('timeliness_score', 0.6) * 0.10
    )
    # w_i = w_i^ret * c_i  (strict confidence gating; floor at 0.05 to avoid silent zeroing)
    confidence_weight = max(0.05, min(conf / 100, 1.0))
    # High-authority sources (e.g. official bodies, tier-1 outlets with trust ≥ 0.85)
    # get a 1.4× amplifier so a single authoritative source is not overwhelmed by a
    # cluster of moderate-trust sources with incorrect classifications.
    trust_score = res.get('trust_score', res.get('authority_score', 0.5))
    authority_amplifier = 1.40 if trust_score >= 0.85 else 1.0
    return retrieval_weight * confidence_weight * authority_amplifier

def _beta_confidence(winning_weight: float, total_weight: float) -> int:
    """
    Beta-posterior confidence (Laplace-smoothed MAP estimate):
        P(claim_direction | evidence) = (W_win + 1) / (W_total + 2)
    Maps [0.5, 1.0] -> [50, 100] after clipping to [50, 97].
    """
    posterior = (winning_weight + 1.0) / (total_weight + 2.0)
    return round(min(97, max(50, posterior * 100)))


def _compute_consistency(winning_weight: float, total_weight: float) -> int:
    """
    Consistency = max(W_S, W_R) / W_T * 100.
    Range: [50, 100] when both sides have evidence; 100 when unanimous.
    """
    return round((winning_weight / total_weight) * 100)


def decide_final_verdict(support_weight, refute_weight, explicit_count, used_local_fallback, support_count, refute_count):
    # W_T = W_S + W_R
    total_explicit_weight = support_weight + refute_weight
    if explicit_count == 0 or total_explicit_weight < 0.25:
        return "NOT ENOUGH INFO", 0, 0

    winning_verdict = "TRUE" if support_weight > refute_weight else "FALSE"
    winning_weight = max(support_weight, refute_weight)
    losing_weight = min(support_weight, refute_weight)
    # agreement_ratio = W_win / W_T  (consistency as a ratio)
    agreement_ratio = winning_weight / total_explicit_weight
    margin = winning_weight - losing_weight
    if winning_verdict == "TRUE":
        winning_count = support_count
        losing_count = refute_count
    else:
        winning_count = refute_count
        losing_count = support_count
    average_winning_weight = winning_weight / max(winning_count, 1)

    if support_count > 0 and refute_count == 0:
        # Prefer at least 2 agreeing sources for a strong TRUE verdict
        if support_count >= 2 and winning_weight >= 0.32 and average_winning_weight >= 0.26:
            confidence = _beta_confidence(winning_weight, total_explicit_weight)
            return "TRUE", confidence, 100
        # Single source: two tiers.
        # High-trust/high-confidence single source (e.g. fifa.com with NLI score ~78%)
        # produces weights in the 0.38–0.54 range — the old threshold of 0.55 was too
        # conservative and caused NOT ENOUGH INFO despite clear evidence.
        if support_count == 1 and winning_weight >= 0.38 and average_winning_weight >= 0.32:
            confidence = min(65, _beta_confidence(winning_weight, total_explicit_weight))
            return "TRUE", confidence, 100
        return "NOT ENOUGH INFO", 0, 100

    if refute_count > 0 and support_count == 0:
        # Prefer at least 2 agreeing sources for a strong FALSE verdict
        if refute_count >= 2 and winning_weight >= 0.32 and average_winning_weight >= 0.26:
            confidence = _beta_confidence(winning_weight, total_explicit_weight)
            return "FALSE", confidence, 100
        # Mirror the same lower threshold for single-source refutation
        if refute_count == 1 and winning_weight >= 0.38 and average_winning_weight >= 0.32:
            confidence = min(65, _beta_confidence(winning_weight, total_explicit_weight))
            return "FALSE", confidence, 100
        return "NOT ENOUGH INFO", 0, 100

    consistency = _compute_consistency(winning_weight, total_explicit_weight)

    if winning_weight < 0.60:
        return "NOT ENOUGH INFO", 0, consistency

    if agreement_ratio < 0.64 or margin < 0.10:
        return "NOT ENOUGH INFO", 0, consistency

    if winning_count == 1 and average_winning_weight < 0.70 and not used_local_fallback:
        return "NOT ENOUGH INFO", 0, consistency

    if winning_count <= losing_count:
        return "NOT ENOUGH INFO", 0, consistency

    confidence = _beta_confidence(winning_weight, total_explicit_weight)
    return winning_verdict, confidence, consistency

def normalize_page_title(page_id: str):
    return normalize_text(
        (page_id or "")
        .replace("_", " ")
        .replace("-LRB-", " ")
        .replace("-RRB-", " ")
        .replace("-LSB-", " ")
        .replace("-RSB-", " ")
    )

def sentence_score(sentence: str, subject_tokens, predicate_tokens, corpus_sentences=None):
    tokens = set(tokenize(sentence))
    if not tokens:
        return 0

    subject_score = sum(token in tokens for token in subject_tokens) * 3
    predicate_score = sum(matches_equivalent(token, tokens) for token in predicate_tokens)
    conflict_bonus = 2 if detect_region_conflict(predicate_tokens, tokens) else 0
    negation_bonus = 2 if has_negated_predicate(predicate_tokens, sentence) else 0
    query_text = " ".join(subject_tokens + predicate_tokens)
    tfidf_score = calculate_tfidf_similarity(query_text, sentence, corpus_texts=corpus_sentences)

    return (
        subject_score +
        predicate_score +
        conflict_bonus +
        negation_bonus +
        (tfidf_score * 6)
    )

def select_best_local_snippet(text: str, subject_tokens, predicate_tokens, top_n: int = 4):
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text or "") if s.strip()]
    if not sentences:
        return (text or "").strip()

    ranked = sorted(
        sentences,
        key=lambda sentence: sentence_score(
            sentence,
            subject_tokens,
            predicate_tokens,
            corpus_sentences=sentences
        ),
        reverse=True
    )
    # Pick the top-N most-relevant sentences, but restore original document order
    # so the returned passage reads naturally rather than as a jumble.
    top_set = set(ranked[:top_n])
    ordered = [s for s in sentences if s in top_set]
    return " ".join(ordered)

def find_local_page_by_id(page_id: str):
    needle = f'"id": "{page_id}"'
    try:
        result = subprocess.run(
            ["rg", "-n", "-m", "1", "-F", needle, "."],
            cwd=WIKI_PAGES_DIR,
            capture_output=True,
            text=True,
            check=False
        )
        if result.returncode == 0 and result.stdout:
            match = result.stdout.splitlines()[0].split(":", 2)
            if len(match) == 3:
                return json.loads(match[2])
    except FileNotFoundError:
        pass

    for path in sorted(WIKI_PAGES_DIR.glob("wiki-*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                if needle in raw_line:
                    return json.loads(raw_line)

    return None

def search_local_wiki(claim: str, max_results: int = 5):
    subject, predicate = extract_subject_and_predicate(claim)
    subject_tokens = tokenize(subject)
    predicate_tokens = tokenize(predicate)
    if not subject_tokens:
        return []

    local_results = []
    seen_titles = set()
    page_candidates = []
    # Use subject_tokens (already cleaned/stop-word-filtered) rather than the raw
    # subject string, so that any residual auxiliary words don't pollute the wiki ID.
    title_subject = "_".join(word.capitalize() for word in subject_tokens)
    page_candidates.extend([title_subject, f"Geography_of_{title_subject}"])

    relation_target_tokens = []
    if "capital" in predicate_tokens:
        relation_target_tokens = extract_capital_target(predicate)
    elif "currency" in predicate_tokens:
        relation_target_tokens = extract_currency_target(predicate)

    if relation_target_tokens:
        relation_title = "_".join(word.capitalize() for word in relation_target_tokens)
        page_candidates.extend([relation_title, f"History_of_{relation_title}_currency"])

    for page_id in page_candidates:
        data = find_local_page_by_id(page_id)
        if not data:
            continue

        page_title = normalize_page_title(data.get("id", ""))
        if page_title in seen_titles:
            continue

        snippet = select_best_local_snippet(data.get("text", ""), subject_tokens, predicate_tokens)
        local_results.append({
            "title": data.get("id", "").replace("_", " "),
            "body": snippet,
            "href": f"https://en.wikipedia.org/wiki/{data.get('id', '')}",
            "source_name": "LocalWiki",
            "trust_score": LOCAL_WIKI_TRUST_SCORE
        })
        seen_titles.add(page_title)

        if len(local_results) >= max_results:
            return local_results

    relation_query = None
    if relation_target_tokens and "currency" in predicate_tokens:
        relation_query = rf"(official currency|currency of).*\b{relation_target_tokens[-1]}\b|\b{relation_target_tokens[-1]}\b.*(official currency|currency)"
    elif relation_target_tokens and "capital" in predicate_tokens:
        relation_query = rf"capital(?: city)? of .*\b{relation_target_tokens[-1]}\b|\b{relation_target_tokens[-1]}\b.*capital"

    if relation_query:
        try:
            result = subprocess.run(
                ["rg", "-n", "-m", str(max_results), "-i", relation_query, "."],
                cwd=WIKI_PAGES_DIR,
                capture_output=True,
                text=True,
                check=False
            )
            if result.returncode == 0 and result.stdout:
                for line in result.stdout.splitlines():
                    parts = line.split(":", 2)
                    if len(parts) != 3:
                        continue
                    data = json.loads(parts[2])
                    page_title = normalize_page_title(data.get("id", ""))
                    if page_title in seen_titles:
                        continue
                    snippet = select_best_local_snippet(data.get("text", ""), subject_tokens, predicate_tokens)
                    local_results.append({
                        "title": data.get("id", "").replace("_", " "),
                        "body": snippet,
                        "href": f"https://en.wikipedia.org/wiki/{data.get('id', '')}",
                        "source_name": "LocalWiki",
                        "trust_score": LOCAL_WIKI_TRUST_SCORE
                    })
                    seen_titles.add(page_title)
                    if len(local_results) >= max_results:
                        return local_results
        except FileNotFoundError:
            pass

    return local_results

def claim_requires_explicit_relation(claim: str):
    _, requires_explicit_relation = evaluate_structured_evidence(claim, "")
    return requires_explicit_relation

def result_identity(result):
    href = normalize_text(result.get("href", ""))
    if href:
        return ("href", href)
    return (
        "title-body",
        normalize_text(result.get("title", "")),
        normalize_text(result.get("body", ""))[:160],
    )

def merge_search_results(primary_results, supplemental_results):
    merged = []
    seen = set()

    for result in list(primary_results or []) + list(supplemental_results or []):
        identity = result_identity(result)
        if identity in seen:
            continue
        merged.append(result)
        seen.add(identity)

    return merged

def retrieve_candidate_results(claim: str, search_query: str, requires_explicit_relation: bool):
    raw_results, search_errors = search_web(search_query, max_results=15)
    used_local_fallback = False
    local_results = []

    if requires_explicit_relation:
        local_results = search_local_wiki(claim, max_results=5)

    if not raw_results:
        raw_results = local_results or search_local_wiki(claim, max_results=5)
        used_local_fallback = bool(raw_results)
    elif local_results:
        raw_results = merge_search_results(local_results, raw_results)

    return raw_results, used_local_fallback, search_errors


def process_search_results(claim: str, claim_tokens, raw_results, trust_overrides: dict = None):
    processed = []

    # ── Enrich thin DDGS snippets with the full article text ─────────────────
    # DDGS .text() returns search-result excerpts (~150 chars). When the body is
    # short and trafilatura is available, fetch the actual page and replace the
    # stub with up to 3 000 characters of real article content so that NLI and
    # LLM evaluation operate on substantive text rather than headlines.
    for r in raw_results:
        current_body = (r.get('body') or '').strip()
        # Skip local-wiki results (already full text) and already-long bodies
        if r.get('source_name') == 'LocalWiki':
            continue
        if len(current_body) < 300:
            url = r.get('href', '')
            full = fetch_full_text(url)
            if full and len(full) > len(current_body):
                r['body'] = full[:3000]

    result_corpus = [
        clean_snippet_text(r.get('body') or r.get('title') or "")
        for r in raw_results
    ]

    for r in raw_results:
        if 'source_name' in r and 'trust_score' in r:
            name, base_trust_score = r['source_name'], r['trust_score']
        else:
            name, base_trust_score = get_domain_info(r.get('href', ''))
        domain = get_result_domain(r.get('href', ''))

        result_text = r.get('body') or r.get('title') or ""
        combined_text = " ".join(
            part for part in (
                clean_snippet_text((r.get('title') or "").strip()),
                clean_snippet_text((r.get('body') or "").strip())
            )
            if part
        )

        relevance_score = calculate_relevance_score(
            claim_tokens,
            result_text,
            corpus_texts=result_corpus
        )
        structured_probe, _ = evaluate_structured_evidence(claim, combined_text)
        if structured_probe is not None:
            relevance_score = max(relevance_score, 0.55)

        quality_score = calculate_source_quality_score(r)
        relation_score = calculate_relation_match_score(claim, combined_text)
        timeliness_score = calculate_timeliness_score(claim, r)
        authority_score = calculate_authority_score(name, base_trust_score)
        composite_score = calculate_composite_score(
            authority_score,
            relevance_score,
            quality_score,
            relation_score=relation_score,
            timeliness_score=timeliness_score
        )

        processed.append({
            **r,
            "source_name": name,
            "domain": domain,
            "base_trust_score": base_trust_score,
            "trust_score": authority_score,
            "authority_score": authority_score,
            "relevance_score": relevance_score,
            "quality_score": quality_score,
            "relation_score": relation_score,
            "timeliness_score": timeliness_score,
            "composite_score": composite_score
        })

    return select_top_sources(processed, limit=8, claim=claim, trust_overrides=trust_overrides)


# ---------------------------------------------------------------------------
# Full-article paragraph fetching
# For high-trust sources where the DuckDuckGo snippet is too short (<250 chars)
# we attempt to download the actual article and extract the paragraph most
# relevant to the claim.  This gives the NLI model a full sentence of context
# rather than a truncated snippet.
# ---------------------------------------------------------------------------

def _strip_html(raw_html: str) -> str:
    """Remove HTML tags and decode entities, returning plain text."""
    # Drop entire <script> and <style> blocks first
    text = re.sub(
        r'<(script|style)[^>]*>.*?</(script|style)>',
        ' ', raw_html, flags=re.DOTALL | re.IGNORECASE
    )
    text = re.sub(r'<[^>]+>', ' ', text)          # strip remaining tags
    text = html.unescape(text)                     # &amp; → &, &lt; → <, etc.
    return re.sub(r'\s+', ' ', text).strip()


# Maximum number of sources per claim for which we attempt a full fetch.
# Keep this low to cap worst-case added latency (each fetch has a 4 s timeout).
_MAX_FETCH_SOURCES = 2


def _fetch_article_paragraph(url: str, claim_tokens, timeout: float = 4.0):
    """
    Fetch the article at *url* and return the single paragraph (≥80 chars)
    that is most relevant to the claim tokens.

    Returns None on any network/parse failure or if no paragraph scores
    at least 2 claim-token matches (avoids returning off-topic boilerplate).
    Download is capped at 512 KB so this stays responsive.
    """
    if not url or not url.startswith(("http://", "https://")):
        return None
    try:
        req = _URLRequest(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; FactChecker/1.0; +research)"},
        )
        with _urlopen(req, timeout=timeout) as resp:
            content_type = resp.headers.get("Content-Type", "")
            if "html" not in content_type.lower():
                return None
            raw = resp.read(512_000).decode("utf-8", errors="replace")
    except Exception:
        return None

    plain = _strip_html(raw)
    # Split on blank lines or sentence boundaries followed by multiple spaces
    chunks = re.split(r'\n{2,}|(?<=[.!?])\s{2,}', plain)
    paragraphs = [c.strip() for c in chunks if len(c.strip()) >= 80]
    if not paragraphs:
        return None

    claim_set = set(claim_tokens)

    def _score(p: str) -> int:
        return len(set(tokenize(normalize_text(p))).intersection(claim_set))

    # Only scan the first 60 paragraphs — most articles put the lede at the top
    best = max(paragraphs[:60], key=_score)
    return best if _score(best) >= 2 else None


def build_evidence_analysis(claim: str, final_search_data, used_local_fallback: bool, claim_tokens=None):
    evidence_nodes, source_authorities = [], []
    support_weight, refute_weight = 0.0, 0.0
    explicit_count = 0
    support_count = 0
    refute_count = 0

    # Resolve claim tokens once for use in full-paragraph enrichment
    _fetch_tokens = claim_tokens or list(tokenize(normalize_text(claim)))
    _fetched_count = 0

    for i, res in enumerate(final_search_data):
        title = clean_snippet_text((res.get('title') or "").strip())
        body = clean_snippet_text((res.get('body') or "").strip())

        # Full-paragraph enrichment: attempt to fetch the real article body for
        # high-trust sources where the DuckDuckGo snippet is too short to give
        # the NLI model meaningful context.
        if (
            _fetched_count < _MAX_FETCH_SOURCES
            and res.get("trust_score", 0) >= 0.70
            and len(body) < 250
            and res.get("href", "").startswith(("http://", "https://"))
        ):
            fetched = _fetch_article_paragraph(res["href"], _fetch_tokens)
            if fetched:
                body = fetched
                _fetched_count += 1
                print(f"[FETCH] Enriched snippet from {res.get('source_name', '?')} "
                      f"({len(body)} chars)")

        display_text = body or title or res.get('href') or "No textual content available."
        analysis_text = " ".join(part for part in (title, body) if part) or display_text
        source_authorities.append({"name": res['source_name'], "score": round(res['trust_score'] * 100)})

        # Extract the publication year from the evidence for temporal grounding.
        # This lets NLI and timeliness scoring know whether the evidence is stale
        # relative to what the claim is asserting (e.g. a 2019 article cannot
        # confirm something claimed to be true in 2026).
        raw_evidence_years = extract_years(
            " ".join(p for p in (title, body, str(res.get("date", ""))) if p)
        )
        evidence_year = max(raw_evidence_years) if raw_evidence_years else None

        analysis = evaluate_evidence(claim, analysis_text, evidence_year=evidence_year)
        verdict = analysis.get("verdict", "NOT ENOUGH INFO")
        conf = analysis.get("confidence", 0)

        status = "neutral"
        if verdict == "SUPPORTS":
            status = "supports"
            support_weight += calculate_evidence_weight(res, conf)
            explicit_count += 1
            support_count += 1
        elif verdict == "REFUTES":
            status = "refutes"
            refute_weight += calculate_evidence_weight(res, conf)
            explicit_count += 1
            refute_count += 1

        evidence_nodes.append({
            "id": i,
            "source": res['source_name'],
            "url": res.get('href', '#'),
            "text": display_text,
            "status": status,
            "evaluation_method": analysis.get("method", "heuristic"),
            "trust_score": round(res.get('trust_score', res.get('authority_score', 0.5)), 3),
        })

    # Cross-source corroboration boost
    # When ≥3 completely independent sources (different domains) agree on the
    # same verdict direction, that consensus is much stronger than one source
    # repeating itself.  Boost the winning side's weight by 20%.
    _support_domains = {n["source"] for n in evidence_nodes if n["status"] == "supports"}
    _refute_domains  = {n["source"] for n in evidence_nodes if n["status"] == "refutes"}
    if len(_support_domains) >= 3:
        support_weight *= 1.20
        print(f"[CORROBORATION] {len(_support_domains)} independent sources support "
              f"— weight boosted ×1.20")
    if len(_refute_domains) >= 3:
        refute_weight *= 1.20
        print(f"[CORROBORATION] {len(_refute_domains)} independent sources refute "
              f"— weight boosted ×1.20")

    final_verdict, confidence, consistency = decide_final_verdict(
        support_weight=support_weight,
        refute_weight=refute_weight,
        explicit_count=explicit_count,
        used_local_fallback=used_local_fallback,
        support_count=support_count,
        refute_count=refute_count
    )

    # Contradiction bias: if 2+ independent source domains support AND 2+ refute,
    # the claim is genuinely contested — downgrade to UNCERTAIN rather than picking
    # a side with false confidence.
    if (
        len(_support_domains) >= 2 and len(_refute_domains) >= 2
        and final_verdict in ("TRUE", "FALSE")
        and consistency < 75
    ):
        final_verdict = "UNCERTAIN"
        confidence = min(confidence, 55)
        print(f"[CONTRADICTION] Contested claim detected "
              f"({len(_support_domains)} support / {len(_refute_domains)} refute) "
              f"→ UNCERTAIN")

    # ── High-trust authoritative source veto ────────────────────────────────
    # If an official/tier-1 source (trust ≥ 0.90) explicitly supports or
    # refutes the claim, and the opposing sources are all lower-trust
    # (average ≤ 0.72), the authoritative source should dominate regardless
    # of how many lower-quality sources are on the other side.
    # This fixes the common failure mode where a cluster of generic articles
    # that misclassify a negated claim out-vote a single authoritative body.
    _support_trust_scores = [n["trust_score"] for n in evidence_nodes if n["status"] == "supports"]
    _refute_trust_scores  = [n["trust_score"] for n in evidence_nodes if n["status"] == "refutes"]
    _max_support_trust = max(_support_trust_scores) if _support_trust_scores else 0.0
    _max_refute_trust  = max(_refute_trust_scores)  if _refute_trust_scores  else 0.0
    _avg_refute_trust  = (sum(_refute_trust_scores) / len(_refute_trust_scores)) if _refute_trust_scores else 0.0
    _avg_support_trust = (sum(_support_trust_scores) / len(_support_trust_scores)) if _support_trust_scores else 0.0

    if (
        final_verdict in ("FALSE", "NOT ENOUGH INFO", "UNCERTAIN")
        and _max_support_trust >= 0.90
        and _avg_refute_trust <= 0.72
        and support_count >= 1
    ):
        final_verdict = "TRUE"
        confidence = min(68, max(55, confidence or 55))
        print(f"[HIGH-TRUST VETO] Authoritative support (trust={_max_support_trust:.2f}) "
              f"overrides {refute_count} low-trust refuting sources "
              f"(avg_trust={_avg_refute_trust:.2f}) → TRUE")

    elif (
        final_verdict in ("TRUE", "NOT ENOUGH INFO", "UNCERTAIN")
        and _max_refute_trust >= 0.90
        and _avg_support_trust <= 0.72
        and refute_count >= 1
    ):
        final_verdict = "FALSE"
        confidence = min(68, max(55, confidence or 55))
        print(f"[HIGH-TRUST VETO] Authoritative refutation (trust={_max_refute_trust:.2f}) "
              f"overrides {support_count} low-trust supporting sources "
              f"(avg_trust={_avg_support_trust:.2f}) → FALSE")

    if used_local_fallback and explicit_count == 0:
        final_message = "Web search was unavailable, and the local sources did not explicitly support or refute the claim."
    elif used_local_fallback:
        final_message = "Web search was unavailable, so local wiki evidence was used."
    elif explicit_count == 0:
        final_message = "Sources were found, but none of the snippets explicitly supported or refuted the claim."
    elif final_verdict == "NOT ENOUGH INFO":
        final_message = "The top sources disagree or are too weak to support a reliable verdict."
    else:
        final_message = None

    update_source_graph_with_evidence(evidence_nodes, final_verdict)

    for node in evidence_nodes:
        source = node.get('source', '')
        if source:
            source_trust_scores[source] = source_ranking_graph.get_source_rank(source)

    return {
        "verdict": final_verdict,
        "confidence": confidence,
        "consistency": consistency,
        "source_authority": source_authorities,
        "evidence_nodes": evidence_nodes,
        "message": final_message,
        "llm_available": LLM_STATUS["available"]
    }


async def verify_claim(request: ClaimRequest):
    search_query = generate_search_query(request.claim)
    claim_tokens = tokenize(request.claim)
    requires_explicit_relation = claim_requires_explicit_relation(request.claim)

    raw_results, used_local_fallback, search_errors = retrieve_candidate_results(
        request.claim,
        search_query,
        requires_explicit_relation
    )

    if not raw_results:
        message = (
            "No evidence could be retrieved from the web search providers."
            if not search_errors else
            f"No evidence could be retrieved from the web search providers. {search_errors[0]}"
        )
        return {
            "verdict": "NOT ENOUGH INFO",
            "confidence": 0,
            "consistency": 0,
            "source_authority": [],
            "evidence_nodes": [],
            "search_query": search_query,
            "message": message
        }

    final_search_data = process_search_results(
        request.claim, claim_tokens, raw_results,
        trust_overrides=request.trust_overrides
    )
    analysis_result = build_evidence_analysis(request.claim, final_search_data, used_local_fallback, claim_tokens)

    return {
        "claim": request.claim,
        **analysis_result
    }


async def deep_dive_claim(request: DeepDiveRequest):
    summary_data = generate_deep_dive_summary(
        claim=request.claim,
        verdict=request.verdict,
        evidence_nodes=request.evidence_nodes
    )
    return {
        "summary": summary_data["summary"],
        "llm_used": summary_data["llm_used"],
        "llm_available": LLM_STATUS["available"],
        "references": summary_data["references"]
    }
