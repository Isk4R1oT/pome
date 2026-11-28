# Trust Demo: PoME end-to-end over a real vLLM server

Стенд для ответа на вопрос «где мы на самом деле по безопасности»: чат-UI →
OpenAI-compatible trust-proxy → vLLM с захватом proofs внутри worker'а →
верификатор с независимой эталонной моделью. Каждый ответ получает вердикт
`VERIFIED-SOFT / DEGRADED / REJECTED`, а провайдер мошенник может имитироваться
тремя способами.

```
[UI] ──> [verifier :8080 — CLIENT] ──> [provider :8090 — OPERATOR] ──> [vLLM :8000 + PoME plugin]
            │ reference model            │ passthrough + envelope           │ per-request row streams
            │ canary pool (private!)     │ evil modes (ghost/posthoc/       │ inside EngineCore worker,
            │ verdicts                   │ forged-proofs)                   │ batching attribution via
            ▼                            ▼                                  ▼ _prepare_inputs plan
     [trust panel]               [no trust logic by design]          [/tmp/pome_capture/<prompt_hash>.npy]
```

Роли разделены намеренно: провайдер не знает про канарейки (их пул живёт
у клиента), поэтому не может их распознать и пропустить. Весь недоверенный
код — `provider.py`; `verifier_service.py` — совесть системы.

## Компоненты

| Файл | Роль |
|---|---|
| `src/pome/instrument/vllm_server.py` | запускает `vllm serve` с моделью, зарегистрированной через ModelRegistry-обёртку; hook на `model.norm` живёт ВНУТРИ worker-процесса (vLLM V1 EngineCore), пишет rows в `--capture-dir` |
| `examples/trust_demo/provider.py` | сторона оператора: passthrough + сборка envelope; `--evil` ghost/posthoc/forged-proofs; никакой trust-логики |
| `examples/trust_demo/verifier_service.py` | сторона клиента: эталонная модель, приватный пул канареек, независимая верификация, verdict |
| `examples/trust_demo/static/index.html` | чат-UI с trust-панелью |
| `examples/trust_demo/run_experiments.py` | матрица сценариев + нагрузка + prefix-cache |

## Честные ограничения (зашиты в дизайн, не скрыты)

1. **enforce_eager обязателен**: CUDA-graph replay не исполняет python hooks.
   Graph-safe захват = ring-buffer ядро (следующий этап).
2. **Захват точен для batch=1 на forward**; при батчеванном forward шаг
   пропускается → coverage падает → верификатор отдаёт DEGRADED, никогда не
   «тихий pass». Per-request proofs под continuous batching — следующий этап.
3. **Reference-модель живёт рядом с served-моделью** (демо на одной 24GB карте:
   1.7B + 0.6B). Для продакшна верификатор — отдельный хост/сервис.

## Сценарии мошенничества (`--evil`)

| Режим | Что делает провайдер | Кто ловит |
|---|---|---|
| `ghost` | сервит дешёвую 0.6B под именем 1.7B, захват — с реальной (чужой) модели | proofs: активации не сходятся с манифестом → REJECTED |
| `posthoc` | генерирует честно, затем подменяет текст ответа | request_digest/hash-chain → REJECTED |
| `forged-proofs` | генерирует ghost-моделью, потом «чеканит» proofs целевой моделью по ghost-тексту | **proofs валидны** → VERIFIED-SOFT; ловят только канарейки (quality control tasks) → REJECTED при включённых ✱ |

✱ — это документированная дыра протокола (спека 02 §6, threat model): proofs
доказывают «транскрипт согласован с моделью», не «модель генерировала». Экономика
атаки закрывается золотыми заданиями + выборочной реэкзекуцией (docs/03).

## Запуск

```bash
pip install -e '.[dev]' fastapi uvicorn requests
mkdir -p /tmp/pome_capture

python3 -m pome.instrument.vllm_server --model Qwen/Qwen3-1.7B \
    --port 8000 --capture-dir /tmp/pome_capture --max-num-seqs 1 &

python3 examples/trust_demo/proxy.py --model Qwen/Qwen3-1.7B \
    --evil-model Qwen/Qwen3-0.6B --port 8080 --capture-dir /tmp/pome_capture &

python3 examples/trust_demo/run_experiments.py   # полная матрица
# UI: http://<host>:8080/
```
