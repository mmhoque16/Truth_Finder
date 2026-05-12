#!/usr/bin/env python3
from backend.main import heuristic_evaluate_evidence

# Test the problematic claim
claim = "New York is a city of UK"
evidence = "New York is a major city in the USA, located in New York State."

result = heuristic_evaluate_evidence(claim, evidence)
print(f"Claim: {claim}")
print(f"Evidence: {evidence}")
print(f"Result: {result}")
print()

# Test with different variations
test_cases = [
    ("New York is a city of USA", "New York is a major city in the USA, located in New York State.", "Should SUPPORT"),
    ("Paris is a city of Germany", "Paris is the capital of France.", "Should REFUTE"),
    ("Tokyo is in Japan", "Tokyo is the capital and largest city in Japan.", "Should SUPPORT"),
    ("London is a major city of France", "London is the capital of the United Kingdom.", "Should REFUTE"),
]

for test_claim, test_evidence, expected in test_cases:
    result = heuristic_evaluate_evidence(test_claim, test_evidence)
    print(f"Claim: {test_claim}")
    print(f"Evidence: {test_evidence}")
    print(f"Result: {result}")
    print(f"Expected: {expected}")
    print()
