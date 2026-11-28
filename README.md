# PoME — Proof of Model Execution

Открытый протокол верификации LLM-инференса: криптографическая связка «ответ ↔ манифест модели ↔ запрос», работающая **без secure-железа** (Tier SOFT) и усиливаемая аппаратной аттестацией (Tier FULL) там, где она есть.

Провайдер ставит плагин в свой inference-движок (vLLM или SGLang) — одна строка при запуске. Клиент проверяет каждый ответ SDK на своей стороне. Запросы и ответы никому не уходят: наружу выходят только хэши и доказательства.

## Тиры доверия

| Тир | Железо | Источник доверия | Гарантия |
|---|---|---|---|
| `VERIFIED-FULL` | NVIDIA CC (H100+) + CPU TEE (TDX/SNP) | Аттестация NRAS + guest measurement + подпись внутри enclave | Целостность среды + идентичность модели + конфиденциальность промптов |
| `VERIFIED-SOFT` | Любое | Активационные proofs (TOPLOC-style) + пересчёт на эталоне | Транскрипт согласован с весами из манифеста |
| `DEGRADED` | Любое | Частичное покрытие proofs | Структура валидна, proofs неполные |
| `REJECTED` | — | — | Расхождение proofs / hash-chain / freshness |
| `UNSUPPORTED` | — | — | Неизвестный манифест/движок |

Ключевое свойство: тир **выводится верификатором**, сервер лишь подсказывает (`tier_hint`), но никогда не определяет результат.

## Почему не TEE-only и не zk

- TEE-only: требует дорогого железа — недоступно большинству площадок. Наш критерий: работает на любом GPU.
- zk-доказательства инференса стоят десятки процентов GPU-времени и чувствительны к float-недетерминизму. Статистические proofs (TOPLOC) дают детекцию подмены при измеренном overhead ~0% и переживают недетерминизм ядер.

## Архитектура

```
src/pome/
├── manifest.py        # ModelManifest: Merkle-root весов, дайджесты, JWS-подпись
├── envelope.py        # ResponseEnvelope: чанки proofs, hash-chain, nonce
├── canonical.py       # канонизация запроса/транскрипта
├── trajectory.py      # цепочки агентных вызовов (prev_ref)
├── attestation.py     # Tier FULL: аттестационный блок + backend-интерфейс
├── audit.py           # адаптивный аудит: репутационное расписание проверок
├── verifier.py        # SDK верификации + policy engine + вердикты
├── client.py          # клиентский SDK
├── receipts.py        # подписанные расписки верификации (офлайн-проверяемые)
├── registry.py        # transparency log манифестов (append-only, hash-chained)
├── pool.py            # подписанные пулы канареек (механизм открыт, контент — нет)
├── rating.py          # формула рейтинга провайдеров (пересчитываемая из лога)
├── proofs/
│   ├── base.py        # ProofEngine: интерфейс вычисления/валидации
│   ├── naive.py       # эталонная реализация (numpy, CPU)
│   ├── projection.py  # проекционные proofs
│   └── toploc.py      # адаптер над PrimeIntellect-ai/toploc
└── instrument/
    ├── vllm_plugin.py    # capture-плагин vLLM (CUDA-graph safe, ~0% overhead)
    ├── vllm_server.py    # лаунчер capture-enabled vLLM сервера
    ├── sglang_plugin.py  # capture-плагин SGLang
    └── sglang_ext/       # внешний model-package для SGLang
```

## Quickstart

Провайдер (vLLM):

```bash
pip install pome[instrument] vllm
python -m pome.instrument.vllm_server --model Qwen/Qwen3-0.6B --port 8000
# обычный OpenAI-совместимый сервер; capture работает под CUDA-графами,
# prefix cache и speculative decoding
```

Клиент:

```python
from pome import Verifier, Policy
from pome.verifier import DictManifestRegistry

verifier = Verifier(
    registry=DictManifestRegistry({manifest.digest(): manifest}),
    policy=Policy(),  # min_tier=VERIFIED-SOFT по умолчанию
)
verdict = verifier.verify(envelope, expected_request_digest, reference_model, engine)
# verdict.tier: VERIFIED-SOFT / DEGRADED / REJECTED / UNSUPPORTED
```

SGLang: `SGLANG_EXTERNAL_MODEL_PACKAGE=pome.instrument.sglang_ext` при запуске сервера.

## Статус

Работает и проверено на GPU:

- vLLM-плагин: honest path VERIFIED-SOFT; подмена весов, свап токенов, replay, rebinding → REJECTED (см. `examples/gpu_poc/RESULTS.md`).
- Overhead захвата: ~0% против stock vLLM (A4000, Qwen3-0.6B и Qwen3-8B-AWQ, c=1–16, включая контекст 112k токенов; steady-state decode).
- SGLang-адаптер: 16/16 VERIFIED под CUDA-графами (0.5.10.post1); overhead +2–5% (A4000, Qwen3-0.6B, c=1–8).
- 46 unit-тестов, включая негативные векторы атак (`tests/test_negative_vectors.py`).

В работе: Tier FULL (NRAS-бэкенд), публичный реестр как сервис.

## Документация

- `docs/01-threat-model.md` — модель угроз
- `docs/02-protocol-spec.md` — спецификация протокола
- `docs/03-verification-scheme.md` — схема верификации и её экономика
- `docs/07-speculative-decoding.md` — что аттестуется под speculative decoding

## Лицензия

Apache-2.0.
