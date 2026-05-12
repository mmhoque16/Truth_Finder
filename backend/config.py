import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

from openai import OpenAI

try:
    from source_ranking import SourceRankingGraph, EvidenceImportanceRanker
except ImportError:
    from .source_ranking import SourceRankingGraph, EvidenceImportanceRanker


BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

load_dotenv(ROOT_DIR / ".env")
load_dotenv(BASE_DIR / ".env")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
LLM_MODEL = os.getenv("FACT_CHECK_LLM_MODEL", "mistralai/mistral-7b-instruct")

client = (
    OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)
    if OPENROUTER_API_KEY
    else None
)

TRUST_SCORES = {
    "reuters.com": 1.0, "apnews.com": 1.0, "bbc.com": 0.95,
    "nytimes.com": 0.95, "wsj.com": 0.95, "theguardian.com": 0.90,
    "wikipedia.org": 0.85, "espn.com": 0.90, "uefa.com": 1.0,
    "bloomberg.com": 0.95, "investopedia.com": 0.85,
    "reddit.com": 0.2, "twitter.com": 0.1, "x.com": 0.1,
    "facebook.com": 0.1, "quora.com": 0.2, "blogspot.com": 0.1,
    "fifa.com": 1.0, "goal.com": 0.80, "skysports.com": 0.85,
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "he", "her", "his", "in", "into", "is", "it", "its", "of", "on",
    "or", "that", "the", "their", "this", "to", "was", "were", "will", "with"
}

NEGATION_TERMS = {"not", "never", "no", "neither", "nor", "without"}
RELATION_BOUNDARY_TOKENS = {
    "and", "with", "which", "that", "who", "where", "from", "in", "on", "at",
    "for", "to", "by", "as", "after", "before", "during", "while", "is", "was",
    "are", "were", "has", "have", "had"
}

TOKEN_EQUIVALENTS = {
    "asian": {"asian", "asia"},
    "european": {"european", "europe"},
    "african": {"african", "africa"},
    "american": {"american", "america", "americas"},
    "oceanian": {"oceanian", "oceania"},
    "yuan": {"yuan", "renminbi", "rmb"},
    "renminbi": {"yuan", "renminbi", "rmb"},
    "rmb": {"yuan", "renminbi", "rmb"},
    "cny": {"yuan", "renminbi", "rmb", "cny"},
    "pound": {"pound", "sterling"},
    "sterling": {"pound", "sterling"},
    "football": {"football", "soccer", "fifa"},
    "soccer": {"football", "soccer", "fifa"},
    "fifa": {"football", "soccer", "fifa"},
}

# Maps a canonical country token (lower-case, matching COUNTRY_EQUIVALENTS keys)
# to the set of tokens that represent its official currency.
# Used as a knowledge-base fallback in has_currency_support_or_refutation when
# the evidence snippet does not contain an explicit "X is the currency of Y"
# sentence pattern.
COUNTRY_CURRENCY_MAP: dict = {
    "china":          {"yuan", "renminbi", "rmb", "cny"},
    "chinese":        {"yuan", "renminbi", "rmb", "cny"},
    "uk":             {"pound", "sterling", "gbp"},
    "united kingdom": {"pound", "sterling", "gbp"},
    "britain":        {"pound", "sterling", "gbp"},
    "england":        {"pound", "sterling", "gbp"},
    "usa":            {"dollar", "usd"},
    "united states":  {"dollar", "usd"},
    "america":        {"dollar", "usd"},
    "eurozone":       {"euro", "eur"},
    "france":         {"euro", "eur"},
    "germany":        {"euro", "eur"},
    "italy":          {"euro", "eur"},
    "spain":          {"euro", "eur"},
    "japan":          {"yen", "jpy"},
    "japanese":       {"yen", "jpy"},
    "india":          {"rupee", "inr"},
    "indian":         {"rupee", "inr"},
    "russia":         {"ruble", "rouble", "rub"},
    "russian":        {"ruble", "rouble", "rub"},
    "canada":         {"dollar", "cad"},
    "canadian":       {"dollar", "cad"},
    "australia":      {"dollar", "aud"},
    "australian":     {"dollar", "aud"},
    "switzerland":    {"franc", "chf"},
    "swiss":          {"franc", "chf"},
    "brazil":         {"real", "brl"},
    "brazilian":      {"real", "brl"},
    "mexico":         {"peso", "mxn"},
    "mexican":        {"peso", "mxn"},
    "south korea":    {"won", "krw"},
    "korean":         {"won", "krw"},
    "saudi arabia":   {"riyal", "sar"},
    "turkey":         {"lira", "try"},
    "turkish":        {"lira", "try"},
    "egypt":          {"pound", "egp"},
    "sweden":         {"krona", "sek"},
    "norway":         {"krone", "nok"},
    "denmark":        {"krone", "dkk"},
    "poland":         {"zloty", "pln"},
    "indonesia":      {"rupiah", "idr"},
    "thailand":       {"baht", "thb"},
    "philippines":    {"peso", "php"},
    "nigeria":        {"naira", "ngn"},
    "south africa":   {"rand", "zar"},
    "ukraine":        {"hryvnia", "uah"},
    "czech republic": {"koruna", "czk"},
    "hungary":        {"forint", "huf"},
    "israel":         {"shekel", "ils"},
    "pakistan":       {"rupee", "pkr"},
    "bangladesh":     {"taka", "bdt"},
}

COUNTRY_EQUIVALENTS = {
    "uk": {"uk", "united kingdom", "britain", "british", "england", "scotland", "wales", "northern ireland"},
    "united kingdom": {"uk", "united kingdom", "britain", "british", "england", "scotland", "wales", "northern ireland"},
    "britain": {"uk", "united kingdom", "britain", "british", "england", "scotland", "wales", "northern ireland"},
    "usa": {"usa", "us", "united states", "america", "american", "us"},
    "united states": {"usa", "us", "united states", "america", "american"},
    "france": {"france", "french"},
    "germany": {"germany", "german"},
    "china": {"china", "chinese"},
    "japan": {"japan", "japanese"},
    "india": {"india", "indian"},
    "russia": {"russia", "russian"},
    "canada": {"canada", "canadian"},
    "australia": {"australia", "australian"},
    "mexico": {"mexico", "mexican"},
    "brazil": {"brazil", "brazilian"},
}

REGION_EQUIVALENTS = {
    "europe": {"europe", "european"},
    "western europe": {"western europe", "western european", "west europe", "west european"},
    "southern europe": {"southern europe", "southern european", "south europe", "south european"},
    "northern europe": {"northern europe", "northern european", "north europe", "north european"},
    "eastern europe": {"eastern europe", "eastern european", "east europe", "east european"},
    "central europe": {"central europe", "central european"},
    "asia": {"asia", "asian"},
    "east asia": {"east asia", "east asian", "eastern asia", "eastern asian"},
    "south asia": {"south asia", "south asian", "southern asia", "southern asian"},
    "southeast asia": {"southeast asia", "southeast asian", "south east asia", "south east asian"},
    "africa": {"africa", "african"},
    "north africa": {"north africa", "north african", "northern africa", "northern african"},
    "south america": {"south america", "south american"},
    "north america": {"north america", "north american"},
    "oceania": {"oceania", "oceanian"},
}

REGION_PARENT = {
    "western europe": "europe",
    "southern europe": "europe",
    "northern europe": "europe",
    "eastern europe": "europe",
    "central europe": "europe",
    "east asia": "asia",
    "south asia": "asia",
    "southeast asia": "asia",
    "north africa": "africa",
}

REGION_CONTEXT_TOKENS = {
    "country", "nation", "state", "region", "continent", "located", "situated",
    "based", "lies", "part", "city", "europe", "european", "asia", "asian",
    "africa", "african", "america", "american", "oceania", "oceanian"
}

WINNER_RELATION_TOKENS = {
    "champion", "champions", "winner", "winners", "won", "win", "wins",
    "winning", "title", "holder", "holders",
    # hosting / venue claims
    "host", "hosts", "hosted", "hosting", "organise", "organize",
    "organised", "organized", "held", "venue",
}

COMPETITION_CONTEXT_TOKENS = {
    "cup", "world", "fifa", "football", "soccer", "championship",
    "tournament", "league", "final", "finals", "euro", "uefa"
}

WINNER_CANDIDATE_STOPWORDS = (
    STOPWORDS |
    WINNER_RELATION_TOKENS |
    COMPETITION_CONTEXT_TOKENS |
    {"current", "reigning", "defending", "national", "team", "men", "mens", "women", "womens"}
)

LOCAL_WIKI_TRUST_SCORE = 0.85
WIKI_PAGES_DIR = BASE_DIR / "data" / "wiki-pages"

source_ranking_graph = SourceRankingGraph(damping_factor=0.85, max_iterations=100)
evidence_importance_ranker = EvidenceImportanceRanker(source_ranking_graph)
source_trust_scores = {}

LLM_STATUS = {
    "available": bool(client),
    "last_error": None if client else "OPENROUTER_API_KEY not set"
}
EVIDENCE_VERDICTS = {"SUPPORTS", "REFUTES", "NOT ENOUGH INFO"}
