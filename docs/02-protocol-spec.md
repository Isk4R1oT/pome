# PoME Protocol Spec v0.1

Нормативный документ. Всё, что здесь описано, — контракт; реализация в `src/pome/` является референсом.

## 1. Model Manifest

Манифест идентифицирует модель как набор артефактов. Формат — детерминированный JSON (ключи сортированы, без пробелов, UTF-8), подпись — JWS (Ed25519, detached, `EdDSA`).

```json
{
  "pome_manifest_version": "0.1",
  "model_id": "Qwen/Qwen3-14B",
  "model_revision": "f3f49a8",
  "created_at": "2026-11-23T00:00:00Z",
  "weights_merkle_root": "<hex sha256>",
  "weights_files": [{"name": "model-00001-of-00006.safetensors",
                     "size": 4151323008, "sha256": "<hex>"}],
  "tokenizer_digest": "<hex>",
  "config_digest": "<hex>",
  "generation_config_digest": "<hex>",
  "quantization": {"format": "none", "bits": 16},
  "proof_profile": {
    "system": "pome-naive",
    "system_version": "0.1",
    "chunk_size": 32,
    "top_k": 8,
    "max_mismatch_ratio": 0.10
  },
  "publisher": {"kind": "upstream", "key_id": "<jwk thumbprint>"}
}
```

Правила:
- **Proof profile** — пороги и параметры proof-системы являются **данными манифеста, не константами кода** (в toploc-experiments пороги захардкожены в скрипте — это источник тихих расхождений; здесь они едут в манифесте и подписаны). Верификатор обязан отвергать envelope, proven под иным профилем, и fail-closed на неизвестной комбинации система/версия: неизвестное = fail, никогда не pass.
- **Weights Merkle root** строится листьями `(file_name, file_sha256)` в лексикографическом порядке имён. Это позволяет верификатору проверить подмножество файлов (Merkle path) без полной загрузки.
- `publisher.kind = "upstream"` — манифест подписан издателем модели (идеал для open-weight). `"self"` — подписан оператором сервиса; верификатор обязан помечать такой манифест как self-asserted и применять policy строже.
- Дайджесты tokenizer/config считаются по канонизированному содержимому файлов (байты как есть; канонизация — вопрос версионирования, в 0.1 — сырые байты).

## 2. Response Envelope

Контейнер результата инференса. Детерминированный JSON.

```json
{
  "pome_envelope_version": "0.1",
  "manifest_ref": "<hex sha256 манифеста>",
  "request_digest": "<hex>",
  "tier_hint": "SOFT",
  "engine": {"name": "vllm", "version": "0.32.0", "gpu": "NVIDIA RTX 4090"},
  "issued_at": "2026-11-23T00:00:01Z",
  "chunks": [
    {"index": 0, "token_count": 32,
     "tokens": "<token ids, base64 or hex>",
     "proof": "<bytes, base64>",
     "prev": "<hex sha256 chunk_{i-1} или genesis>"}
  ],
  "chain_head": "<hex sha256 последнего chunk'а>"
}
```

Правила:
- **Hash-chain**: `chunk.prev = sha256(канонизированный chunk_{i-1})`. Пустое для chunk 0 (genesis = `sha256(manifest_ref || request_digest)`). Подмена содержимого любого чанка или splice/перестановка ломает chain. Усечение хвоста chain сам по себе не ловит (chain валиден для любого префикса) — оно ловится биндингом на клиенте: клиент считает полученные токены стрима, и их число обязано совпадать с суммой `token_count` envelope; расхождение → REJECTED на уровне приёмки.
- **request_digest = sha256(canonical_request)**, где `canonical_request` — канонизированный JSON `{prompt_token_ids, sampling_params}`. Привязка к точной токен-последовательности, а не к строке промпта: динамические плейсхолдеры и RAG-контент — часть входа, proof покрывает фактический вход.
- **tier_hint** — только подсказка. Верификатор выводит тир сам и не доверяет полю.
- `engine` — self-asserted, в Tier SOFT никакой гарантии не несёт.
- В Tier FULL к envelope добавляется `attestation: {nras_token, tee_measurement}` и весь envelope подписывается ключом из enclave (`signature` поле JWS).

## 3. Токены и транскрипты агентов

Для агентных циклов каждый вызов модели — отдельный envelope. Вход вызова N включает выходы вызовов 1..N−1 (включая результаты инструментов), поэтому подмена любого промежуточного шага ломает chain следующего вызова. Верификация траектории = последовательная верификация envelope'ов с нарастающим контекстом.

## 4. Proof Engine

Интерфейс (`src/pome/proofs/base.py`):

```python
class ProofEngine(Protocol):
    chunk_size: int  # токенов на proof (32)
    def commit_chunk(self, hidden_states: FloatTensor, token_ids: IntTensor) -> bytes: ...
    def validate_chunk(self, proof: bytes, hidden_states: FloatTensor, token_ids: IntTensor) -> bool: ...
```

- Семантика proof — привязка активаций последнего скрытого слоя к токенам чанка. Конкретное кодирование (polynomial congruence à la TOPLOC) — сменная деталь реализации; контракт фиксирует только размер чанка и отсутствие ложных срабатываний на честном float-nondeterminism в пределах калиброванных порогов.
- `naive.py` — эталонная реализация для тестов и спецификации (не interop-совместима с библиотекой toploc; interop — задача адаптера `toploc.py`).

## 5. Verdict и Policy

```python
class Tier(StrEnum):
    VERIFIED_FULL = "VERIFIED-FULL"
    VERIFIED_SOFT = "VERIFIED-SOFT"
    DEGRADED = "DEGRADED"
    REJECTED = "REJECTED"
    UNSUPPORTED = "UNSUPPORTED"
```

Порядок проверок верификатора (каждая Failure → соответствующий verdict):
1. Манифест известен (реестр/allowlist), подпись валидна → иначе `UNSUPPORTED`.
2. Структура envelope, hash-chain, `request_digest` соответствует заявленному запросу, nonce уникален в окне freshness → иначе `REJECTED`.
3. Валидация proofs против эталонной модели: все чанки сошлись → `VERIFIED-SOFT`; сошлись не все (допустимый режим частичного покрытия) → `DEGRADED`; любое расхождение → `REJECTED`.
4. Только если присутствует валидная аттестация (Tier FULL поля), применяется `VERIFIED-FULL`.

Policy engine — отдельный слой: `min_tier`, allowlist манифестов, freshness-окно, допустимые `publisher.kind`, список доверенных attestation-корней. Вердикт без policy — технический; с policy — решение о приёмке.

## 6. Явные негарантии Tier SOFT (контракт честности)

Tier SOFT **не** гарантирует: целостность окружения исполнения; идентичность железа; то, что промпт не был прочитан оператором; качество ответа. Известная дыра: спекулятивная подмена (модель-призрак генерирует, целевая честно валидирует proofs). Против рационального оператора это закрывается вне протокола (контрольные задания со свежим золотом, выборочная реэкзекуция, репутация) — см. `03-verification-scheme.md`.
