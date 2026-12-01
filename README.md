---
type: Project Readme
description: Reproducible FP32 ONNX export for FRIDA V2 text-to-page retrieval.
created: "2026-12-01"
---
# FRIDA V2 Visual ONNX

A reproducible ONNX export of the original
[FRIDA-Embeddings-V2-2B](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B)
for text-to-page retrieval. The export keeps the Qwen3.5 vision path and both
embedding heads. The two graphs share one external weights file.

The exporter targets one text or one still image per invocation. Text length
and image grid are dynamic. Feed the original FRIDA processor outputs to ONNX
Runtime. The FastEmbed integration branch exposes the 128-dimensional token vectors
through `LateInteractionMultimodalEmbedding`. The dense graph output has
2,048 dimensions.

- [Validated ONNX snapshot on Hugging Face](https://huggingface.co/ai-babai/FRIDA-Embeddings-V2-2B-visual-onnx/tree/e3c662e783841e48f86544a33ae5d800e50ff5f8)
- [FastEmbed adapter and usage](https://github.com/ai-babai/fastembed/tree/add-frida-v2-visual)
- [Export instructions and graph contract](EXPORT.md)
- [Russian text, page and photo retrieval measurements](benchmarks/README.md)

## Attribution and licensing

The visual ONNX exporter was prepared by **Maksim Popkov**. The exporter
incorporates an adapted GatedDeltaNet recurrence from
[Hugging Face Transformers](https://github.com/huggingface/transformers),
under Apache 2.0. The source code in this repository uses the same license.

The checkpoint, processor, and model rights remain with their original
authors. The export includes the FRIDA MIT license and the Qwen license
notice verbatim from the source checkpoint.
