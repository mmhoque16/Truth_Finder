"""
SpaCy-based NLP utilities for enhanced claim analysis and entity extraction.
Provides NER, dependency parsing, and linguistic analysis capabilities.
"""

import spacy
from typing import List, Tuple, Dict, Set
import re

try:
    from negspacy.negation import Negex  # noqa: F401
    NEGSPACY_AVAILABLE = True
except ImportError:
    NEGSPACY_AVAILABLE = False


def _load_spacy_pipeline():
    try:
        loaded_nlp = spacy.load("en_core_web_sm")
        if NEGSPACY_AVAILABLE and "negex" not in loaded_nlp.pipe_names:
            try:
                loaded_nlp.add_pipe(
                    "negex",
                    config={"chunk_prefix": ["no", "not", "never", "without", "none"]},
                    last=True,
                )
            except Exception as exc:
                print(f"negspaCy could not be added to the pipeline: {exc}")
        return loaded_nlp
    except OSError:
        print("SpaCy model not found. Install with: python -m spacy download en_core_web_sm")
        return None


nlp = _load_spacy_pipeline()


def is_spacy_available() -> bool:
    """Check if SpaCy model is loaded."""
    return nlp is not None


def is_negspacy_available() -> bool:
    """Check if negspaCy is active in the SpaCy pipeline."""
    return nlp is not None and "negex" in nlp.pipe_names


def extract_named_entities(text: str) -> List[Tuple[str, str]]:
    """
    Extract named entities from text using SpaCy NER.
    
    Returns:
        List of (entity_text, entity_label) tuples
        Labels: PERSON, ORG, GPE (geopolitical), DATE, EVENT, etc.
    """
    if not is_spacy_available():
        return []
    
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]


def extract_entities_by_type(text: str, entity_types: List[str] = None) -> Dict[str, List[str]]:
    """
    Extract entities filtered by type.
    
    Args:
        text: Input text
        entity_types: List of entity labels to extract (e.g., ['GPE', 'PERSON'])
                     If None, extracts all types
    
    Returns:
        Dictionary mapping entity type to list of entities
    """
    if not is_spacy_available():
        return {}
    
    doc = nlp(text)
    result = {}
    
    for ent in doc.ents:
        if entity_types and ent.label_ not in entity_types:
            continue
        if ent.label_ not in result:
            result[ent.label_] = []
        result[ent.label_].append(ent.text)
    
    return result


def extract_claim_subjects_and_objects(claim: str) -> Tuple[List[str], List[str]]:
    """
    Extract grammatical subjects and objects from a claim using dependency parsing.
    
    Returns:
        (subjects, objects) - Lists of text spans
    """
    if not is_spacy_available():
        return [], []
    
    doc = nlp(claim)
    subjects = []
    objects = []
    
    for token in doc:
        # nsubj = nominal subject, nsubjpass = passive subject
        if token.dep_ in ("nsubj", "nsubjpass"):
            subject_span = token.head.subtree
            subjects.append(" ".join([w.text for w in subject_span]))
        
        # dobj = direct object, attr = attribute
        if token.dep_ in ("dobj", "attr"):
            objects.append(token.text)
    
    return subjects, objects


def get_lemmatized_tokens(text: str) -> List[str]:
    """
    Get lemmatized (base form) tokens for better matching across word variations.
    E.g., "run", "runs", "running" -> "run"
    """
    if not is_spacy_available():
        return re.findall(r"[a-z0-9]+", text.lower())
    
    doc = nlp(text.lower())
    return [token.lemma_ for token in doc if not token.is_stop and len(token.text) > 2]


def extract_verb_objects(text: str) -> Dict[str, List[str]]:
    """
    Extract verb-object pairs to understand claim structure.
    E.g., "won the World Cup" -> {"won": ["World Cup"]}
    """
    if not is_spacy_available():
        return {}
    
    doc = nlp(text)
    verb_objects = {}
    
    for token in doc:
        if token.pos_ == "VERB":
            verb = token.lemma_
            children_objects = []
            
            for child in token.children:
                if child.dep_ == "dobj":
                    children_objects.append(child.text)
            
            if children_objects:
                verb_objects[verb] = children_objects
    
    return verb_objects


def similarity_based_matching(text1: str, text2: str) -> float:
    """
    Use SpaCy's built-in Word2Vec vectors for semantic similarity.
    Returns similarity score 0-1.
    """
    if not is_spacy_available():
        return 0.0
    
    doc1 = nlp(text1)
    doc2 = nlp(text2)
    
    # Return 0 if vectors not available
    if not doc1.has_vector or not doc2.has_vector:
        return 0.0
    
    return doc1.similarity(doc2)


def extract_locations(text: str) -> List[str]:
    """Extract all geographic/location entities."""
    entities_by_type = extract_entities_by_type(text, entity_types=["GPE", "LOC"])
    locations = entities_by_type.get("GPE", []) + entities_by_type.get("LOC", [])
    return list(set(locations))  # Remove duplicates


def extract_people(text: str) -> List[str]:
    """Extract all person entities."""
    entities_by_type = extract_entities_by_type(text, entity_types=["PERSON"])
    return entities_by_type.get("PERSON", [])


def extract_organizations(text: str) -> List[str]:
    """Extract all organization entities."""
    entities_by_type = extract_entities_by_type(text, entity_types=["ORG"])
    return entities_by_type.get("ORG", [])


def noun_chunks(text: str) -> List[str]:
    """
    Extract noun phrases (multi-word noun chunks).
    E.g., "World Cup" in "won the World Cup"
    """
    if not is_spacy_available():
        return []
    
    doc = nlp(text)
    return [chunk.text for chunk in doc.noun_chunks]


def get_sentence_structure(text: str) -> Dict[str, str]:
    """
    Analyze sentence structure: subject-verb-object triplets.
    Useful for claim understanding.
    """
    if not is_spacy_available():
        return {}
    
    doc = nlp(text)
    structure = {}
    
    for token in doc:
        if token.pos_ == "VERB":
            verb = token.text.lower()
            subject = None
            obj = None
            
            for child in token.children:
                if child.dep_ in ("nsubj", "nsubjpass"):
                    subject = child.text
                elif child.dep_ in ("dobj", "attr"):
                    obj = child.text
            
            if subject and obj:
                structure[verb] = {"subject": subject, "object": obj}
    
    return structure


def is_negated(token_or_text) -> bool:
    """
    Check if a token or text span contains negation.
    Uses negspaCy when available and falls back to dependency/word checks.
    """
    negation_words = {"not", "never", "no", "neither", "nor", "without", "cannot", "can't"}

    if not is_spacy_available():
        if isinstance(token_or_text, str):
            return bool(re.search(r"\b(?:not|never|no|neither|nor|without|cannot|can't)\b", token_or_text.lower()))
        return False

    if isinstance(token_or_text, str):
        doc = nlp(token_or_text)
    else:
        doc = token_or_text

    if hasattr(doc, "__iter__"):
        for token in doc:
            if token.dep_ == "neg" or token.text.lower() in negation_words:
                return True

    if is_negspacy_available():
        if hasattr(doc, "ents"):
            for ent in doc.ents:
                if hasattr(ent._, "negex") and ent._.negex:
                    return True
        if hasattr(doc, "noun_chunks"):
            for chunk in doc.noun_chunks:
                if hasattr(chunk._, "negex") and chunk._.negex:
                    return True

    return False


def phrase_is_negated(text: str, target_terms: List[str] = None) -> bool:
    """
    Check whether a target phrase or predicate terms are specifically negated.
    """
    target_terms = {term.lower() for term in (target_terms or []) if term}
    if not target_terms:
        return is_negated(text)

    negation_words = {"not", "never", "no", "neither", "nor", "without", "cannot", "can't"}

    if not is_spacy_available():
        words = re.findall(r"[a-z0-9]+", text.lower())
        for index, word in enumerate(words):
            if word not in negation_words:
                continue
            window = words[index:index + 6]
            if any(term in window for term in target_terms):
                return True
        return False

    doc = nlp(text)

    for token in doc:
        token_forms = {token.text.lower()}
        if token.lemma_:
            token_forms.add(token.lemma_.lower())

        if target_terms.intersection(token_forms):
            if token.dep_ == "neg" or any(child.dep_ == "neg" for child in token.children):
                return True
            if token.head is not token and any(child.dep_ == "neg" for child in token.head.children):
                return True

    if is_negspacy_available() and hasattr(doc, "noun_chunks"):
        for chunk in doc.noun_chunks:
            chunk_terms = {tok.text.lower() for tok in chunk}
            chunk_terms.update(tok.lemma_.lower() for tok in chunk if tok.lemma_)
            if target_terms.intersection(chunk_terms) and hasattr(chunk._, "negex") and chunk._.negex:
                return True

    return False


def extract_temporal_expressions(text: str) -> List[str]:
    """Extract temporal entities (dates, times, durations)."""
    entities_by_type = extract_entities_by_type(text, entity_types=["DATE", "TIME"])
    temporal = entities_by_type.get("DATE", []) + entities_by_type.get("TIME", [])
    return list(set(temporal))


def tokenize_with_pos_tags(text: str) -> List[Tuple[str, str]]:
    """
    Tokenize text with Part-of-Speech tags.
    Returns list of (token, pos_tag) tuples
    """
    if not is_spacy_available():
        return []
    
    doc = nlp(text.lower())
    return [(token.text, token.pos_) for token in doc if len(token.text) > 1 and not token.is_stop]


def extract_relations(text: str) -> List[Dict[str, str]]:
    """
    Extract subject-predicate-object relations from text.
    Useful for structured fact extraction.
    """
    if not is_spacy_available():
        return []
    
    doc = nlp(text)
    relations = []
    
    for token in doc:
        if token.pos_ == "VERB":
            subject = None
            obj = None
            
            for child in token.children:
                if child.dep_ in ("nsubj", "nsubjpass"):
                    subject = child.text
                elif child.dep_ in ("dobj", "attr", "prep"):
                    obj = child.text
            
            if subject and obj:
                relations.append({
                    "subject": subject,
                    "predicate": token.text,
                    "object": obj
                })
    
    return relations
