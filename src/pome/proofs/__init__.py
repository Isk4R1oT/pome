"""Proof engines: bind activation fingerprints to generated tokens.

The engine interface is the protocol's swappable core. The concrete encoding
(polynomial congruence, LSH over activations, ...) is an implementation
detail; the contract is only: honest float nondeterminism must not cause
false rejection, model/weight/prompt substitution must be detected.

- NaiveCongruenceEngine: reference implementation, numpy-only, CPU. Used by
  the test suite and as an executable spec. NOT interoperable with the
  PrimeIntellect `toploc` package.
- ToplocEngine (toploc.py): adapter for interop with the published scheme.
"""

from pome.proofs.base import ProofEngine, ProofValidationError
from pome.proofs.naive import NaiveCongruenceEngine

__all__ = ["NaiveCongruenceEngine", "ProofEngine", "ProofValidationError"]
