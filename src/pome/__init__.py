"""PoME — Proof of Model Execution protocol."""

from pome.envelope import EnvelopeChunk, ResponseEnvelope
from pome.layer_audit import (
    LayerAuditChallenge,
    LayerAuditOpening,
    LayerAuditVerdict,
    LayerCommitment,
    ShardedSafetensorsStore,
    TransformerArchConfig,
    build_layer_commitment,
    derive_layer_challenge,
    open_layer_audit,
    verify_layer_audit,
)
from pome.manifest import ModelManifest, ProofProfile, PublisherKind
from pome.porw import (
    HttpRangeReader,
    LocalFileRangeReader,
    ResidencyChallenge,
    ResidencyProof,
    ResidencyVerdict,
    SafetensorsIndex,
    prove_residency,
    verify_residency,
)
from pome.verifier import (
    Policy,
    PrefillReferenceModel,
    SinglePassReferenceModel,
    Tier,
    Verdict,
    Verifier,
)

__all__ = [
    "EnvelopeChunk",
    "HttpRangeReader",
    "LayerAuditChallenge",
    "LayerAuditOpening",
    "LayerAuditVerdict",
    "LayerCommitment",
    "LocalFileRangeReader",
    "ModelManifest",
    "Policy",
    "PrefillReferenceModel",
    "ProofProfile",
    "PublisherKind",
    "ResidencyChallenge",
    "ResidencyProof",
    "ResidencyVerdict",
    "ResponseEnvelope",
    "SafetensorsIndex",
    "ShardedSafetensorsStore",
    "SinglePassReferenceModel",
    "Tier",
    "TransformerArchConfig",
    "Verdict",
    "Verifier",
    "build_layer_commitment",
    "derive_layer_challenge",
    "open_layer_audit",
    "prove_residency",
    "verify_layer_audit",
    "verify_residency",
]

__version__ = "0.2.0"
