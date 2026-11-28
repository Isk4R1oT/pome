# Trust Demo Results — 2026-11-24

Стенд: OpenAI chat → trust-proxy (:8080) → vLLM 0.34 (:8000, PoME plugin — захват
внутри EngineCore worker'а) → независимый верификатор с эталонной HF-моделью.
GPU: RTX 3090 24GB (vast.ai, ~$0.17/ч). Модели: Qwen3-1.7B (claimed/reference),
Qwen3-0.6B (ghost).

## Матрица

| Сценарий | Результат | Комментарий |
|---|---|---|
| honest (реальные chat-запросы через vLLM) | **VERIFIED-SOFT** (3/3 + 1/1 после калибровки) | proof coverage 1/1 на запрос; задержка верификации ~1.0–1.1 с на 12–16 токенов |
| **ghost**: 0.6B сервится под именем 1.7B | **REJECTED** («proof validation failed») | после фикса движка (см. ниже); ДО фикса 8/8 ложных VERIFIED — важнейшая находка |
| posthoc: подмена текста после генерации | **REJECTED** 8/8 («request digest mismatch») | digest/hash-chain ловит |
| forged-proofs, канарейки off: ghost-генерация + proofs, начеканенные целевой моделью | **VERIFIED-SOFT** 8/8 | документированная дыра протокола воспроизведена: proofs доказывают согласованность с моделью, не авторство генерации |
| forged-proofs + канарейки (p=0.5) | все канареечные запросы **REJECTED** (6/6 canary fails), некaнареечные — VERIFIED | контрольные задания ловят quality-подмену поверх валидных proofs |
| нагрузка: 16 запросов, 8 потоков, max-num-seqs=8 | 311 tok/s; **13 REJECTED + 3 DEGRADED, 0 ложных VERIFIED** | под continuous batching аттрибуция proofs не поддерживается → fail-closed; пропускная способность vLLM не страдает |
| prefix-cache: 2 запроса с общим префиксом | req1 **VERIFIED-SOFT**; req2 **DEGRADED** | cache-hit пропускает prefill → rows не аттрибутируются (известное ограничение) |

## Ключевая находка: value-only proofs пропускают ghost

Первая версия naive-engine сравнивала только квантованные **значения** top-k,
нормированные по строке. Top-k значения любого LLM близки к максимуму строки —
после нормировки они схлопываются в несколько бин-корзин, и **0.6B-модель
проходила валидацию как 1.7B** (8/8 VERIFIED-SOFT). Фикс: proof включает
**индексы** top-k (какие нейроны сработали — модельно-специфично) + значения;
порог откалиброван на живых данных:

| Калибровка (vLLM-capture vs HF-reference, bf16, Qwen3-1.7B) | match | вердикт |
|---|---|---|
| values-only, step 5%, budget 10% | 84.4% | FAIL (и ghost проходит!) |
| values-only, step 8%, budget 15% | 94.8% | PASS honest, ghost проходит |
| **indices+values, step 8%, budget 15%** | honest PASS, ghost REJECTED | **принято** |

Cross-implementation дрейф (vLLM FlashAttention/фьюзы vs HF eager) — 5.2%
элементов при калибровке; это нижняя граница бюджета для любой пары
«движок-верификатор» и должно ехать в manifest proof_profile.

## Найденные и исправленные проблемы интеграции

1. vLLM 0.34 V1: модель в EngineCore-субпроцессе → in-process hook недостижим;
   решение — `vllm.general_plugins` entry point (регистрация во всех процессах)
   + `--hf-overrides` для architectures (config-dir ломал поиск весов).
2. Сигнатура обёртки: vLLM интроспектирует `__init__` → обязателен
   `def __init__(self, *, vllm_config, prefix="")`.
3. Multi-step decode: один forward иногда обрабатывает 2 токена → эмитим все
   строки decode-шага (иначе сдвиг выравнивания и -1 row).
4. Chat-template: proxy должен токенизировать `apply_chat_template(..., tokenize=False)`→encode.
5. BPE round-trip: текст ответа ≠ исходные token ids → `return_token_ids: true`
   в vLLM-запросе (точные ids).
6. transformers v5: `out.last_hidden_state` больше нет → norm-hook.
7. Инкрементальный сброс rows (иначе файл появляется только со следующим запросом).

## v0.2 run (2026-11-25, RTX A4000 16GB, vLLM 0.34, аудит-фиксы F1–F4)

| Фаза | Результат |
|---|---|
| honest | VERIFIED-SOFT ×4 |
| ghost (0.6B под именем 1.7B) | REJECTED ×4 — батчинг-аттрибуция через `sort_batch_req_ids`-план работает на живом vLLM 0.34 |
| posthoc | REJECTED ×3 (после фикса: проверка decode(token_ids)==content; до фикса проходил — находка аудита) |
| forged-proofs без канареек | VERIFIED-SOFT ×3 (дыра воспроизведена) |
| forged-proofs + канарейки (p=0.5, 8 токенов) | 1 канарея инжектирована, прошла — **недостаточная дискриминация канареек на лёгких промптах при малых n; требуется пул сложнее и больший объём** |
| load (16 конкурентных, max-num-seqs=8) | 1 VERIFIED + 9 REJECTED + 6 HTTP 500, 23 tok/s — **аттрибуция под реальной конкурентностью мисаттрибутирует (REJECTED — безопасно, но не «работает без но»); 500-е требуют разбора (ubatch/prefix-cache в 0.34)** |
| prefix-cache | cold VERIFIED-SOFT, cache-hit DEGRADED (fail-closed, как специфицировано) |

Вывод по приоритету «батчинг без но» (обновление после debug-сессии 62519267):

- Однопоточно под max-num-seqs=8: 7/8 VERIFIED-SOFT (один пограничный 15/64) —
  план-аттрибуция через `sort_batch_req_ids` работает, смешанные шаги
  (decode+prefill в одном форварде) сегментируются корректно.
- Конкурентно: файлы аттрибутируются правильно (cross-match 0.00, перестановки нет,
  position-трейсы сходятся с планом), НО ~35% строк по содержанию не совпадают с
  HF-эталоном (single-stream даёт 95%). Сдвиг по позициям исключён (0.00 обе стороны),
  численный дрейф батчевых ядер слишком мал. Оставшиеся гипотезы: ubatch-подфорварды
  (один план на несколько форвардов) / multi-step scheduling — требуют трассировки
  provenance на уровне сэмплера. НЕ ложных VERIFIED в конкурентных прогонах не было.
- HTTP 500 под нагрузкой: транзиентный ImportError AutoTokenizer у provider'а —
  исправлено (импорт на старте).
- Практический паттерн на сейчас: verified lane с max-num-seqs=1 (полностью
  проверено: honest/ghost/posthoc), конкурентная лента — следующий дебаг-раунд.
- Также найден и исправлен: AttributeError `_pome_is_prefill` на первом форварде.

## Этап 4: graph-safe захват (2026-11-25, финал)

Налог: **−41% → −3.1%** (701 tok/s против стоковых 724 на A4000, CUDA graphs
FULL_AND_PIECEWISE). Механика: gather `hidden[logits_indices]` внутри графа
в постоянные буферы (адреса статичны, индексы динамичны), одна D2H-синхронизация
на шаг через pinned-буферы, host-clip индексов, device-clamp со статической
границей (torch.compile иначе вшивает device-assert и падает при capture),
throttled async flush. `enforce_eager` больше не нужен — **ноль изменений
конфигурации движка**. Матрица под графами: seq 8/8 VERIFIED, conc 16/16
VERIFIED, spec(ngram) 3/3 VERIFIED, prefix-cache 2/2 VERIFIED, ghost 4/4 и
16/16 REJECTED. Найдено по пути: алиасинг pinned-views затирал стримы.

## РЕШЕНИЕ батчинга (2026-11-25, финал)

Проблема: под конкурентным continuous batching точные fingerprints рассыпались
(35-40% флипов) — batch-зависимые kernel-редукции, документированные в литературе
(Detent: 31/32 logprobs флипают от тайлинга; TM: 80/1000 уникальных комплишенов).

Решение (без изменения конфигурации движка, как требовалось):
1. **Аттрибуция v0.3** — каноническая точка vLLM: строки `hidden[logits_indices]`
   (активации, породившие каждый токен) + снапшот `prepare_inputs` +
   `Scheduler.add_request` для имён файлов. Иммунитет к порядку батча,
   prefix-cache и chunked prefill по построению.
2. **TOPLOC-статистика вместо точных fingerprints** — production-proven
   пороги (TEXP=38/128, TMEAN=10, TMEDIAN=8; у Prime Intellect FPR 0.000925%
   на 4M сэмплов в проде на 1250+ GPU). Дрейф поглощается порогами,
   подмена даёт exp=128/128 + mean=1844 — запас ~×100.
3. **Lock эталонного пересчёта** — конкурентные верификации делят модель;
   без сериализации hooks перемешивали строки (exp~100/128 мусор).

Итог live: sequential 8/8, **concurrent 16/16 VERIFIED-SOFT**, ghost REJECTED
с детерминированным запасом. Стоковый vLLM, ноль изменений конфигурации.

## Что эти результаты доказывают и не доказывают

**Доказано (на живом vLLM+GPU):** подмена модели (ghost) и подмена ответа
(posthoc) детектируются с REJECTED; канарейки закрывают forged-proofs
экономически; под нагрузкой нет ложных VERIFIED (fail-closed); prefix-cache
честно деградирует до DEGRADED; пропускная способность под батчингом не страдает.

**Не доказано:** per-request proofs под continuous batching (следующий шаг —
аттрибуция через forward_context metadata); захват под CUDA graphs (ring-buffer
kernel); устойчивость к адаптивному противнику, знающему канарейки (нужен
клиентский пул контроля, не провайдерский); toploc-interop wire-формат
(библиотека собралась из исходников и импортируется — осталась сверка формата);
Tier FULL; внешний security review.
