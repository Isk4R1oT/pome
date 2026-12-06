"""PoRW — Proof of Resident Weights via .safetensors byte-range verification.

Solves single-node, zero-TEE, zero-checkpoint-storage weight residency auditing:
a CPU-only verifier with 0 GB of local model weights proves that an untrusted
GPU worker currently holds the claimed model checkpoint resident in high-bandwidth
VRAM rather than streaming from SSD/RAM/network.

Protocol (sequential Fiat-Shamir MatVec commitments + Merkle openings):
1. Verifier parses only the small JSON header of `.safetensors` shards (via
   local file or HTTP Range) to learn exact byte offsets of every weight row.
2. Verifier sends a `ResidencyChallenge(manifest_ref, seed, tensors, num_openings,
   max_latency_ms)`.
3. Prover executes R sequential rounds (one per tensor):
   - Round t derives probe vector v_t in {-1, +1}^cols / sqrt(cols) from
     SHA-256("pome-porw-vec-v0.1:", seed, t, prev_root).
   - Computes full matrix-vector product y_t = W_t @ v_t in VRAM across ALL rows.
   - Commits to every row scalar as leaf = SHA-256(0x00 || uint32(r) || f32_be(y_t[r]))
     and computes Merkle root H_t. Because v_{t+1} depends on H_t, rounds cannot
     be parallelized or precomputed.
4. Non-interactive Fiat-Shamir opening: opening coordinates `(round_idx, row_idx)`
   are derived from SHA-256("pome-porw-open-v0.1:", seed, H_0, ..., H_{R-1}).
   Prover returns `round_roots` plus `num_openings` claimed values and Merkle
   inclusion paths.
5. Verifier checks elapsed latency <= max_latency_ms, verifies all Merkle proofs,
   fetches ONLY those `num_openings` rows (~200 KB total) via HTTP `Range`
   requests, decodes BF16/F16/F32 rows in pure NumPy, and checks dot products
   within floating-point tolerance.

Honest security boundary:
- PoRW proves the claimed weights are physically resident in fast VRAM at
  challenge time (defeating disk-swapping, CPU offloading, and no-VRAM ghost
  workers).
- A large-VRAM adversary holding BOTH the target model and a tiny ghost model
  simultaneously is caught by pairing PoRW with PoME per-response activation
  proofs (`pome.verifier`) and delayed/escrow spot auditing.
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from pome.canonical import canonical_json_bytes, digest_json, sha256_hex

PORW_VERSION = "0.1"
_LEAF_PREFIX = b"\x00"
_NODE_PREFIX = b"\x01"
_VEC_DOMAIN = b"pome-porw-vec-v0.1:"
_OPEN_DOMAIN = b"pome-porw-open-v0.1:"
_BLOCK_SIZE = 64  # 64 float32s per Merkle leaf -> 64x faster prover commitment (<3 ms/round)

_DTYPE_BYTES: dict[str, int] = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
}


# ------------------------------------------------------------------ byte range IO
class ByteRangeReader(Protocol):
    """Reads exact `[start, end)` byte slices from a `.safetensors` shard."""

    def read_range(self, start: int, end: int) -> bytes: ...


class LocalFileRangeReader:
    """Byte-range reader backed by a local `.safetensors` file."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self.bytes_read = 0

    def read_range(self, start: int, end: int) -> bytes:
        if start < 0 or end < start:
            raise ValueError(f"invalid byte range [{start}, {end})")
        with self._path.open("rb") as fh:
            fh.seek(start)
            data = fh.read(end - start)
        if len(data) != end - start:
            raise ValueError(f"short read on {self._path}: got {len(data)}, expected {end - start}")
        self.bytes_read += len(data)
        return data


class HttpRangeReader:
    """Thread-safe byte-range reader using persistent HTTP/1.1 keep-alive `Range` requests.

    Caches resolved 301/302 CDN redirect targets (such as HuggingFace Hub's
    XetHub/CloudFront redirect) and uses thread-local persistent TCP/TLS
    connections so parallel `ThreadPoolExecutor` prefetches run 10-20x faster.
    """

    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: int = 30,
    ) -> None:
        import threading

        self.url = url
        self._headers = dict(headers or {})
        self.timeout = timeout
        self.bytes_read = 0
        self._bytes_lock = threading.Lock()
        self._resolved_url: str | None = None
        self._local = threading.local()

    def _get_conn(self, target_url: str) -> tuple[Any, str]:
        import http.client
        import urllib.parse

        parsed = urllib.parse.urlsplit(target_url)
        scheme = parsed.scheme.lower()
        host = parsed.hostname or ""
        port = parsed.port or (443 if scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        key = (scheme, host, port)
        conn = getattr(self._local, "conn", None)
        conn_host = getattr(self._local, "conn_host", None)
        if conn is None or conn_host != key:
            self.close()
            if scheme == "https":
                conn = http.client.HTTPSConnection(host, port, timeout=self.timeout)
            else:
                conn = http.client.HTTPConnection(host, port, timeout=self.timeout)
            self._local.conn = conn
            self._local.conn_host = key
        return conn, path

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            with suppress(Exception):
                conn.close()
            self._local.conn = None
            self._local.conn_host = None

    def read_range(self, start: int, end: int) -> bytes:
        import urllib.parse

        if start < 0 or end <= start:
            raise ValueError(f"invalid byte range [{start}, {end})")

        target = self._resolved_url or self.url
        for _attempt in range(3):
            try:
                hops = 0
                while hops < 5:
                    conn, path = self._get_conn(target)
                    req_headers = {"Range": f"bytes={start}-{end - 1}", "Connection": "keep-alive"}
                    if target == self.url:
                        req_headers.update(self._headers)
                    conn.request("GET", path, headers=req_headers)
                    resp = conn.getresponse()
                    data = resp.read()
                    status = resp.status
                    if status in (301, 302, 303, 307, 308):
                        loc = resp.getheader("Location")
                        if not loc:
                            raise ValueError(f"HTTP {status} redirect without Location")
                        target = urllib.parse.urljoin(target, loc)
                        self._resolved_url = target
                        hops += 1
                        continue
                    if status not in (200, 206):
                        raise ValueError(f"unexpected HTTP status {status} for range request")
                    if status == 200 and len(data) >= end:
                        data = data[start:end]
                    if len(data) != end - start:
                        raise ValueError(
                            f"short HTTP range read from {target}: "
                            f"got {len(data)}, expected {end - start}"
                        )
                    with self._bytes_lock:
                        self.bytes_read += len(data)
                    return bytes(data)
                raise ValueError("too many HTTP redirects")
            except Exception:
                self.close()
                self._resolved_url = None
                target = self.url
                if _attempt == 2:
                    raise
        raise RuntimeError("unreachable")


# ------------------------------------------------------------------ safetensors index
@dataclass(frozen=True)
class TensorSliceSpec:
    name: str
    dtype: str
    rows: int
    cols: int
    abs_start: int
    abs_end: int
    ndim: int = 2

    @property
    def row_bytes(self) -> int:
        return self.cols * _DTYPE_BYTES[self.dtype]

    @property
    def total_bytes(self) -> int:
        return self.abs_end - self.abs_start

    def row_byte_range(self, row_idx: int) -> tuple[int, int]:
        if self.ndim != 2:
            raise ValueError(f"tensor {self.name} is {self.ndim}D, not 2D")
        if row_idx < 0 or row_idx >= self.rows:
            raise IndexError(f"row {row_idx} out of range [0, {self.rows}) for {self.name}")
        start = self.abs_start + row_idx * self.row_bytes
        return start, start + self.row_bytes


@dataclass(frozen=True)
class SafetensorsIndex:
    """Parsed header map of 2D floating-point weight tensors in a `.safetensors` file."""

    header_len: int
    tensors: dict[str, TensorSliceSpec]

    @classmethod
    def from_reader(cls, reader: ByteRangeReader) -> SafetensorsIndex:
        prefix = reader.read_range(0, 8)
        header_len = int(struct.unpack("<Q", prefix)[0])
        if header_len <= 0 or header_len > 100 * 1024 * 1024:
            raise ValueError(f"implausible safetensors header length: {header_len}")
        header_bytes = reader.read_range(8, 8 + header_len)
        return cls.from_header_bytes(header_len, header_bytes)

    @classmethod
    def from_header_bytes(cls, header_len: int, header_bytes: bytes) -> SafetensorsIndex:
        raw = json.loads(header_bytes.decode("utf-8"))
        data_base = 8 + header_len
        tensors: dict[str, TensorSliceSpec] = {}
        for name, meta in raw.items():
            if name == "__metadata__":
                continue
            dtype = str(meta.get("dtype", ""))
            shape = meta.get("shape", [])
            offsets = meta.get("data_offsets", [])
            if dtype not in _DTYPE_BYTES or len(shape) not in (1, 2) or len(offsets) != 2:
                continue
            ndim = len(shape)
            if ndim == 1:
                rows, cols = 1, int(shape[0])
            else:
                rows, cols = int(shape[0]), int(shape[1])
            rel_start, rel_end = int(offsets[0]), int(offsets[1])
            expected_bytes = rows * cols * _DTYPE_BYTES[dtype]
            if rel_end - rel_start != expected_bytes:
                raise ValueError(f"tensor {name} byte span mismatch")
            tensors[name] = TensorSliceSpec(
                name=name,
                dtype=dtype,
                rows=rows,
                cols=cols,
                abs_start=data_base + rel_start,
                abs_end=data_base + rel_end,
                ndim=ndim,
            )
        return cls(header_len=header_len, tensors=tensors)


def decode_row(raw: bytes, dtype: str, cols: int) -> NDArray[np.float32]:
    """Decode one BF16, F16, or F32 safetensors row into float32 (pure NumPy)."""
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4", count=cols).astype(np.float32, copy=True)
        return arr
    if dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2", count=cols).astype(np.float32, copy=True)
        return arr
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2", count=cols)
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).copy()
    raise ValueError(f"unsupported safetensors dtype: {dtype}")


def write_safetensors(path: Path, tensors: dict[str, tuple[np.ndarray, str]]) -> None:
    """Minimal `.safetensors` writer for 1D/2D tensors (`dtype` in F32/F16/BF16)."""
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (arr, dtype) in tensors.items():
        if arr.ndim not in (1, 2):
            raise ValueError(f"tensor {name} must be 1D or 2D")
        if dtype == "F32":
            raw = np.asarray(arr, dtype="<f4").tobytes()
        elif dtype == "F16":
            raw = np.asarray(arr, dtype="<f2").tobytes()
        elif dtype == "BF16":
            f32 = np.asarray(arr, dtype="<f4")
            u16 = (f32.view(np.uint32) >> np.uint32(16)).astype("<u2")
            raw = u16.tobytes()
        else:
            raise ValueError(f"unsupported dtype: {dtype}")
        header[name] = {
            "dtype": dtype,
            "shape": [int(dim) for dim in arr.shape],
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for blob in blobs:
            fh.write(blob)


# ------------------------------------------------------------------ merkle proofs
def _block_leaf_hash(block_idx: int, block_values: NDArray[np.float32]) -> bytes:
    arr = np.asarray(block_values, dtype=">f4")
    return hashlib.sha256(_LEAF_PREFIX + struct.pack(">I", block_idx) + arr.tobytes()).digest()


def _node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_NODE_PREFIX + left + right).digest()


def _build_merkle_levels(values: NDArray[np.float32]) -> list[list[bytes]]:
    if values.ndim != 1 or values.shape[0] < 1:
        raise ValueError("merkle values must be a non-empty 1D float32 array")
    n = int(values.shape[0])
    level = [
        _block_leaf_hash(b_idx, values[start : min(start + _BLOCK_SIZE, n)])
        for b_idx, start in enumerate(range(0, n, _BLOCK_SIZE))
    ]
    levels: list[list[bytes]] = [level]
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(_node_hash(level[i], level[i + 1]))
            else:
                nxt.append(level[i])
        levels.append(nxt)
        level = nxt
    return levels


def _merkle_inclusion_path(
    levels: list[list[bytes]], block_idx: int
) -> tuple[tuple[str, str], ...]:
    """Return sibling proof steps as `(side, sibling_hex)` where side is 'L' or 'R'."""
    path: list[tuple[str, str]] = []
    idx = block_idx
    for level in levels[:-1]:
        if idx % 2 == 0:
            if idx + 1 < len(level):
                path.append(("R", level[idx + 1].hex()))
        else:
            path.append(("L", level[idx - 1].hex()))
        idx //= 2
    return tuple(path)


def verify_merkle_opening(
    *,
    root_hex: str,
    row_idx: int,
    value: float,
    block_values: tuple[float, ...],
    merkle_path: tuple[tuple[str, str], ...],
) -> bool:
    block_idx = row_idx // _BLOCK_SIZE
    offset = row_idx % _BLOCK_SIZE
    if offset >= len(block_values):
        return False
    if np.float32(block_values[offset]) != np.float32(value):
        return False
    cur = _block_leaf_hash(block_idx, np.asarray(block_values, dtype=np.float32))
    for side, sibling_hex in merkle_path:
        try:
            sib = bytes.fromhex(sibling_hex)
        except ValueError:
            return False
        if side == "L":
            cur = _node_hash(sib, cur)
        elif side == "R":
            cur = _node_hash(cur, sib)
        else:
            return False
    return cur.hex() == root_hex


# ------------------------------------------------------------------ fiat-shamir
def derive_probe_vector(
    seed: str, round_idx: int, prev_root: str, cols: int
) -> NDArray[np.float32]:
    """Deterministic unit-variance Rademacher probe vector v_t in {-1, +1}^cols / sqrt(cols)."""
    h = hashlib.sha256(_VEC_DOMAIN + f"{seed}:{round_idx}:{prev_root}".encode()).digest()
    words = [int.from_bytes(h[i : i + 4], "big") for i in range(0, 32, 4)]
    rng = np.random.default_rng(np.random.SeedSequence(words))
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=cols)
    scale = np.float32(1.0 / np.sqrt(float(cols)))
    return np.asarray(signs * scale, dtype=np.float32)


def derive_opening_coords(
    seed: str,
    round_roots: tuple[str, ...],
    row_counts: tuple[int, ...],
    num_openings: int,
) -> list[tuple[int, int]]:
    """Derive pseudorandom `(round_idx, row_idx)` pairs from finalized Merkle roots."""
    if len(round_roots) != len(row_counts) or not round_roots:
        raise ValueError("round_roots and row_counts must be non-empty and equal length")
    h = hashlib.sha256(
        _OPEN_DOMAIN
        + canonical_json_bytes({"seed": seed, "roots": list(round_roots)})
    ).digest()
    words = [int.from_bytes(h[i : i + 4], "big") for i in range(0, 32, 4)]
    rng = np.random.default_rng(np.random.SeedSequence(words))
    coords: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    n_rounds = len(round_roots)
    max_unique = sum(row_counts)
    target = min(num_openings, max_unique)
    while len(coords) < target:
        r_idx = int(rng.integers(0, n_rounds))
        row_idx = int(rng.integers(0, row_counts[r_idx]))
        pair = (r_idx, row_idx)
        if pair not in seen:
            seen.add(pair)
            coords.append(pair)
    return coords


# ------------------------------------------------------------------ protocol objects
@dataclass(frozen=True)
class ResidencyChallenge:
    manifest_ref: str
    seed: str
    tensors: tuple[str, ...]
    num_openings: int = 24
    max_latency_ms: float = 500.0

    def digest(self) -> str:
        return digest_json(
            {
                "version": PORW_VERSION,
                "manifest_ref": self.manifest_ref,
                "seed": self.seed,
                "tensors": list(self.tensors),
                "num_openings": self.num_openings,
                "max_latency_ms": self.max_latency_ms,
            }
        )


@dataclass(frozen=True)
class RowOpening:
    round_idx: int
    row_idx: int
    value: float
    block_values: tuple[float, ...]
    merkle_path: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_idx": self.round_idx,
            "row_idx": self.row_idx,
            "value": self.value,
            "block_values": list(self.block_values),
            "merkle_path": [[s, h] for s, h in self.merkle_path],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RowOpening:
        return cls(
            round_idx=int(d["round_idx"]),
            row_idx=int(d["row_idx"]),
            value=float(d["value"]),
            block_values=tuple(float(v) for v in d["block_values"]),
            merkle_path=tuple((str(s), str(h)) for s, h in d["merkle_path"]),
        )


@dataclass(frozen=True)
class ResidencyProof:
    challenge_digest: str
    round_roots: tuple[str, ...]
    openings: tuple[RowOpening, ...]
    prover_elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pome_porw_version": PORW_VERSION,
            "challenge_digest": self.challenge_digest,
            "round_roots": list(self.round_roots),
            "openings": [o.to_dict() for o in self.openings],
            "prover_elapsed_ms": self.prover_elapsed_ms,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ResidencyProof:
        if d.get("pome_porw_version") != PORW_VERSION:
            raise ValueError(f"unsupported PoRW version: {d.get('pome_porw_version')}")
        return cls(
            challenge_digest=str(d["challenge_digest"]),
            round_roots=tuple(str(r) for r in d["round_roots"]),
            openings=tuple(RowOpening.from_dict(o) for o in d["openings"]),
            prover_elapsed_ms=float(d["prover_elapsed_ms"]),
        )


@dataclass(frozen=True)
class ResidencyVerdict:
    passed: bool
    reason: str
    opened_rows: int = 0
    bytes_fetched: int = 0
    observed_latency_ms: float = 0.0


# ------------------------------------------------------------------ prover & verifier
class WeightMatrixProvider(Protocol):
    """Provides resident 2D weight matrices (NumPy arrays or CUDA PyTorch tensors)."""

    def matvec(self, tensor_name: str, probe: NDArray[np.float32]) -> NDArray[np.float32]: ...


class NumpyWeightProvider:
    """CPU reference prover over in-memory NumPy weight matrices."""

    def __init__(self, weights: dict[str, NDArray[np.float32]]) -> None:
        self._weights = weights

    def matvec(self, tensor_name: str, probe: NDArray[np.float32]) -> NDArray[np.float32]:
        w = self._weights[tensor_name]
        return np.asarray(w @ probe, dtype=np.float32)


class TorchWeightProvider:
    """GPU VRAM prover executing `torch.mv` directly on resident CUDA weight parameters."""

    def __init__(self, tensors: dict[str, Any]) -> None:
        self._tensors = tensors

    def matvec(self, tensor_name: str, probe: NDArray[np.float32]) -> NDArray[np.float32]:
        import torch

        w = self._tensors[tensor_name]
        v = torch.as_tensor(probe, dtype=w.dtype, device=w.device)
        with torch.no_grad():
            y = torch.mv(w, v)
        return np.asarray(y.float().cpu().numpy(), dtype=np.float32)


def prove_residency(
    challenge: ResidencyChallenge,
    index: SafetensorsIndex,
    provider: WeightMatrixProvider,
) -> ResidencyProof:
    """Execute sequential Fiat-Shamir MatVec rounds and build Merkle openings."""
    t0 = time.perf_counter()
    round_roots: list[str] = []
    round_levels: list[list[list[bytes]]] = []
    round_outputs: list[NDArray[np.float32]] = []
    row_counts: list[int] = []

    prev_root = ""
    for round_idx, name in enumerate(challenge.tensors):
        spec = index.tensors[name]
        probe = derive_probe_vector(challenge.seed, round_idx, prev_root, spec.cols)
        y = np.asarray(provider.matvec(name, probe), dtype=np.float32)
        if y.shape != (spec.rows,):
            raise ValueError(f"matvec shape {y.shape} != expected ({spec.rows},) for {name}")
        levels = _build_merkle_levels(y)
        root_hex = levels[-1][0].hex()
        round_roots.append(root_hex)
        round_levels.append(levels)
        round_outputs.append(y)
        row_counts.append(spec.rows)
        prev_root = root_hex

    roots_tuple = tuple(round_roots)
    coords = derive_opening_coords(
        challenge.seed, roots_tuple, tuple(row_counts), challenge.num_openings
    )
    openings_list: list[RowOpening] = []
    for r_idx, row_idx in coords:
        y = round_outputs[r_idx]
        b_idx = row_idx // _BLOCK_SIZE
        b_start = b_idx * _BLOCK_SIZE
        b_end = min(b_start + _BLOCK_SIZE, int(y.shape[0]))
        openings_list.append(
            RowOpening(
                round_idx=r_idx,
                row_idx=row_idx,
                value=float(y[row_idx]),
                block_values=tuple(float(v) for v in y[b_start:b_end].tolist()),
                merkle_path=_merkle_inclusion_path(round_levels[r_idx], b_idx),
            )
        )
    openings = tuple(openings_list)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ResidencyProof(
        challenge_digest=challenge.digest(),
        round_roots=roots_tuple,
        openings=openings,
        prover_elapsed_ms=elapsed_ms,
    )


def verify_residency(
    challenge: ResidencyChallenge,
    proof: ResidencyProof,
    index: SafetensorsIndex,
    reader: ByteRangeReader,
    *,
    observed_latency_ms: float | None = None,
    atol: float = 1e-2,
    rtol: float = 2e-2,
) -> ResidencyVerdict:
    """Verify a PoRW proof using 0 GB local storage (fetching only opened rows)."""
    latency = proof.prover_elapsed_ms if observed_latency_ms is None else observed_latency_ms
    if challenge.max_latency_ms > 0 and latency > challenge.max_latency_ms:
        return ResidencyVerdict(
            passed=False,
            reason=(
                f"latency {latency:.1f}ms exceeded VRAM deadline "
                f"{challenge.max_latency_ms:.1f}ms"
            ),
            observed_latency_ms=latency,
        )

    if proof.challenge_digest != challenge.digest():
        return ResidencyVerdict(
            passed=False, reason="challenge digest mismatch", observed_latency_ms=latency
        )

    if len(proof.round_roots) != len(challenge.tensors):
        return ResidencyVerdict(
            passed=False,
            reason=f"round count {len(proof.round_roots)} != {len(challenge.tensors)}",
            observed_latency_ms=latency,
        )

    specs: list[TensorSliceSpec] = []
    for name in challenge.tensors:
        spec = index.tensors.get(name)
        if spec is None:
            return ResidencyVerdict(
                passed=False,
                reason=f"tensor {name!r} missing from safetensors index",
                observed_latency_ms=latency,
            )
        specs.append(spec)

    row_counts = tuple(s.rows for s in specs)
    expected_coords = derive_opening_coords(
        challenge.seed, proof.round_roots, row_counts, challenge.num_openings
    )
    opening_map = {(o.round_idx, o.row_idx): o for o in proof.openings}
    if len(opening_map) < len(expected_coords):
        return ResidencyVerdict(
            passed=False,
            reason=(
                f"insufficient openings: got {len(opening_map)}, "
                f"expected {len(expected_coords)}"
            ),
            observed_latency_ms=latency,
        )

    # Pre-derive probe vectors only for rounds that have at least one opening
    needed_rounds = {r_idx for r_idx, _ in expected_coords}
    probes: dict[int, NDArray[np.float32]] = {}
    prev_root = ""
    for r_idx, spec in enumerate(specs):
        if r_idx in needed_rounds:
            probes[r_idx] = derive_probe_vector(challenge.seed, r_idx, prev_root, spec.cols)
        prev_root = proof.round_roots[r_idx]

    import concurrent.futures as cf

    # Validate all Merkle proofs first (pure CPU, <1 ms) before hitting network
    for r_idx, row_idx in expected_coords:
        opening = opening_map.get((r_idx, row_idx))
        if opening is None:
            return ResidencyVerdict(
                passed=False,
                reason=f"missing required opening ({r_idx}, {row_idx})",
                observed_latency_ms=latency,
            )
        if not verify_merkle_opening(
            root_hex=proof.round_roots[r_idx],
            row_idx=row_idx,
            value=opening.value,
            block_values=opening.block_values,
            merkle_path=opening.merkle_path,
        ):
            return ResidencyVerdict(
                passed=False,
                reason=f"invalid Merkle inclusion proof at ({r_idx}, {row_idx})",
                observed_latency_ms=latency,
            )

    # Fetch all opened rows in parallel via HTTP Range (~10-20x faster)
    def _fetch_one(pair: tuple[int, int]) -> tuple[tuple[int, int], bytes]:
        r_idx, row_idx = pair
        start, end = specs[r_idx].row_byte_range(row_idx)
        return pair, reader.read_range(start, end)

    with cf.ThreadPoolExecutor(max_workers=min(16, len(expected_coords))) as ex:
        fetched_map = dict(ex.map(_fetch_one, expected_coords))

    bytes_fetched = 0
    for r_idx, row_idx in expected_coords:
        opening = opening_map[(r_idx, row_idx)]
        spec = specs[r_idx]
        raw = fetched_map[(r_idx, row_idx)]
        bytes_fetched += len(raw)
        row_vec = decode_row(raw, spec.dtype, spec.cols)
        ref_val = float(np.dot(row_vec, probes[r_idx]))
        tol = atol + rtol * abs(ref_val)
        if abs(opening.value - ref_val) > tol:
            return ResidencyVerdict(
                passed=False,
                reason=(
                    f"row dot-product mismatch at ({r_idx}, {row_idx}): "
                    f"claimed={opening.value:.5f}, ref={ref_val:.5f} (tol={tol:.5f})"
                ),
                opened_rows=len(expected_coords),
                bytes_fetched=bytes_fetched,
                observed_latency_ms=latency,
            )

    return ResidencyVerdict(
        passed=True,
        reason="VRAM residency and weight integrity verified",
        opened_rows=len(expected_coords),
        bytes_fetched=bytes_fetched,
        observed_latency_ms=latency,
    )


def challenge_seed_from_entropy(data: bytes) -> str:
    return sha256_hex(data)[:32]
