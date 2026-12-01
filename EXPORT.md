---
type: Export Guide
description: Локальная сборка двух ONNX-графов FRIDA V2 и контракт входов для текстового запроса и страницы.
created: "2026-12-01"
---

# Экспорт FRIDA-Embeddings-V2-2B

Экспортируйте из локального [checkpoint FRIDA](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B/tree/bb08c032dd20ce5612ec644a989f90097574aac0).
Нужны веса, конфигурации Sentence Transformers и обе лицензии оригинала. Экспортер
проверяет SHA-256 весов backbone, проекции и `tokenizer.json`. Для установки
зависимостей используйте Python 3.12 или 3.13 и совместимую пару PyTorch/Torchvision.

```bash
python -m pip install 'torch==2.8.0' 'torchvision==0.23.0' \
  'transformers==5.19.0' 'sentence-transformers[image]==6.3.0' \
  'onnx==1.20.0' 'onnxruntime==1.32.0'
python export_frida.py /path/to/weights/source /path/to/weights/onnx-fp32
```

Команда создаёт новый каталог. `text.onnx` и `image.onnx` используют один
относительный файл `weights.data` объёмом 8,87 ГБ. Держите три файла
рядом с оригинальными processor, tokenizer, chat template и лицензиями.
ONNX Runtime открывает граф по пути на диске.

Эта конфигурация использовалась для полного FP32-паритета на macOS arm64.
На Linux x86-64 с Transformers 5.24.1 и ONNX 1.22.0 сгенерированы
те же два графа и файл весов. На обеих платформах проверен ONNX Runtime 1.32.0.

## Контракт

| Тензор | Dtype | Форма | Граф |
| --- | --- | --- | --- |
| `input_ids` | int64 | `[1, S]` | оба |
| `attention_mask` | int64 | `[1, S]` | оба |
| `pixel_values` | float32 | `[P, 1536]` | image |
| `image_grid_thw` | int64 | `[1, 3]` | image |
| `sentence_embedding` | float32 | `[1, 2048]` | оба |
| `multivector_embeddings` | float32 | `[1, S, 128]` | оба |

Обработайте запрос и RGB-страницу по отдельности штатным FRIDA chat template
с `add_generation_prompt=True`. Для точно такого же препроцессинга, как при
экспорте, используйте `SentenceTransformer.preprocess([input])` на оригинальном
checkpoint. Вызов принимает один элемент и одну картинку для графа `image`.
Длина `S` и число патчей `P` динамические. Для картинки `T=1`, высота и ширина
сетки чётные, а `P=H×W`. Процессор формирует один непрерывный блок из `P/4`
плейсхолдеров. Граф строит позиции mRoPE из входных тензоров. В MaxSim используйте
строки, где `attention_mask == 1`.

Графы FP32 используют ONNX opset 20. GatedDeltaNet выполняет рекуррентный проход
по токенам. Vision attention имеет квадратичную стоимость по числу патчей.
Поддержанный сценарий PoC ограничен одиночным запросом или изображением.

## Происхождение

Веса и процессор принадлежат ai-forever и Qwen. Snapshot сохраняет оригинальные
`LICENSE` и `LICENSE-Qwen`. Реализация использует слои Qwen3.5 из Transformers
и адаптирует рекуррентный GatedDeltaNet из файла
[`modeling_qwen3_5.py`](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py)
по Apache-2.0. Исходники экспортера также распространяются по Apache-2.0. Вклад Максима Попкова (Maksim Popkov) — ONNX-экспорт FRIDA V2
и протокол проверки паритета.
