---
type: Benchmark Report
description: Russian text and image retrieval measurements with pinned inputs and per-query rankings.
created: "2026-12-01"
---

# Russian retrieval with FRIDA Embeddings V2 ONNX

These measurements use four small, fixed candidate pools. Each row represents a Russian query ranked against every item in its pool. The text and visual experiments used the same FP32 weights, conversion revision `e3c662e783841e48f86544a33ae5d800e50ff5f8` and ONNX Runtime 1.32.0. GPU runs disabled TF32. [ONNX artifacts](https://huggingface.co/ai-babai/FRIDA-Embeddings-V2-2B-visual-onnx/tree/e3c662e783841e48f86544a33ae5d800e50ff5f8)

## Retrieval quality

See [metrics.csv](metrics.csv) for nDCG@10 and Recall@10. The [compressed rankings](rankings.json.gz) give candidate IDs, positive IDs and the first ten hits of each method per query. All four pools use binary relevance. Each query has equal weight. Unjudged pairs contribute zero. For MaxSim, each query token contributes its highest cosine over the document's valid tokens. The cascade scores the top 30 dense candidates with MaxSim.

| Pool | FP32 dense | FP32 dense → MaxSim@30 | FP32 full MaxSim | Baseline on the same pool |
| --- | ---: | ---: | ---: | --- |
| MIRACL ru dev | 0.855 | 0.866 | 0.866 | BM25 0.649 |
| RiaNews test | 0.790 | 0.874 | 0.874 | BM25 0.810 |
| MWS pages | 0.693 | 0.836 | 0.836 | ColModernVBERT MaxSim 0.134 |
| XM3600 photographs | 0.967 | 0.986 | 0.986 | SigLIP 2 0.925, CLIP ViT-B/32 0.111 |

Entries are nDCG@10. On MIRACL, full MaxSim raised mean nDCG@10 while Recall@10 moved from 0.985 to 0.972. At 30 candidates the cascade improved nDCG@10 for seven MIRACL queries, tied for nine and decreased it for eight. On RiaNews, BM25 ranked above the dense-only model. On the two visual pools, 30 dense candidates retain 62.5% and 46.9% of each gallery. These results establish behavior on these samples. A production-scale collection requires its own shortlist-recall measurement.

## Which queries and candidates were used?

| Dataset | Queries | Candidates | Relevance and selection |
| --- | ---: | ---: | --- |
| MIRACL ru dev | 24 | 283 passages | Original Russian dev judgments. Sampled by seeded hash among questions whose judged passages were present in the pinned text extract. Included all their judgments and 32 background items. |
| RiaNews test | 24 | 312 news articles | Russian headline matched to its source article. For each headline, took the known match and 12 BM25 negatives from the 704,344-article source corpus, then ranked the union. |
| MWS Vision Bench, reasoning VQA ru | 24 | 48 pages | 24 business and 24 personal pages. A question was relevant to its annotated page or pages. This uses QA source-page links as retrieval labels. |
| XM3600 | 64 | 64 photographs | Two human-written Russian captions for each of 32 photographs, plus 32 distractor photos. Both captions share the same target. |

For the text sets the sampling seed was `frida-ru-retrieval-v1`. The two visual samples used seed `20261201`. Full-corpus scores can differ substantially from scores on these restricted pools. The original model card reports separate MIRACL scores under revised judgments and ruViDoRe scores under the authors' in-house labels.

- [MIRACL topics and qrels](https://huggingface.co/datasets/miracl/miracl/tree/5be20db9509754dadad47689368639fcec739c00/miracl-v1.0-ru) · [Passage texts](https://huggingface.co/datasets/mteb/MIRACLRetrieval_ru_top_250_only_w_correct/tree/14c31172a04a77c5bff5e8f6d72067436b8d13ae)
- [RiaNewsRetrieval](https://huggingface.co/datasets/mteb/RiaNewsRetrieval/tree/7588ef23a26729778157784eb6522e1341ff7c16)
- [MWS Vision Bench](https://huggingface.co/datasets/MTSAIR/MWS-Vision-Bench/tree/8f9e77a4b329b930698e94874b98f482ff00192d)
- [XM3600 annotations](https://github.com/google/crossmodal-3600/tree/ad44c380c86cb1240666361caabaf5684507d0ef)
- [Original FRIDA model card and evaluation protocol](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B/blob/bb08c032dd20ce5612ec644a989f90097574aac0/README.md)

## Input and runtime settings

Text inference used one example per call on RunPod. Queries were capped at 64 tokens and documents at 128, including the single-user chat wrapper and generation suffix. The cap affected 231 of 283 MIRACL passages and 302 of 312 RiaNews articles. Passages with a title used the model's `title: {title} | text: {text}` format. BM25 used the full documents, Russian Snowball stemming, k1 of 1.2 and b of 0.75. Its statistics were fitted on each evaluation pool. The text-only INT8 conversion used the CPU execution provider. [INT8 artifact](https://huggingface.co/guest363/frida-embeddings-v2-2b-int8-onnx/tree/5404b73df66c89218df14c6d6386dccf8f1182ee)

[Latency measurements](latency.csv) separate ORT forward time from exact NumPy search over precomputed vectors. The text run used an NVIDIA A40 and Intel Xeon Gold 6342, eight ORT threads, one search thread and batch size one. FP32 was executed with CUDA EP and `use_tf32=0`; guest363 INT8 ran on CPU in a separate process. Both used ORT 1.32 with sequential execution and graph optimization disabled. Peak process RSS was 3.94 GiB (FP32) and 2.79 GiB (INT8). FP32 peak device memory was 15,859 MiB, sampled every 200 ms. These timings apply to the pinned artifacts, current sequence caps and configured providers.

The visual FP32 run used an NVIDIA A40, one image at a time, and requested both heads. Before model preprocessing, pages were limited to 262,144 pixels and photographs to 131,072 pixels with preserved aspect ratio. Median ORT forward time was 2.58 s/page and 0.87 s/photo. The image-stage device-memory peak was 10,739 MiB, sampled every 350 ms. Baselines used the same original images and queries and their own image processors. The ColModernVBERT comparison ran on macOS CPU. Compare retrieval scores on the same pool. Timing across different hardware, precision, image budgets and preprocessing is model- and configuration-specific. [ColModernVBERT](https://huggingface.co/Qdrant/colmodernvbert/tree/b2e872d04c5c456ae798598b293b2da153eb4223) · [CLIP](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) · [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2)


## Sensitivity to document length

A separate paired FP32 run retained eight queries per text dataset and their judged and hard candidates. Raising the document cap from 128 to 512 tokens changed cascade nDCG@10 from 0.804 to 0.837 on MIRACL (83 documents) and from 0.908 to 0.891 on RiaNews (104 articles). Median document forward time increased from 0.81 to 1.79 s and from 0.80 to 3.71 s, respectively. Compare lengths within each nested pool. [Context limits, truncation counts, accuracy and latency](document-context.csv)

## FastEmbed and Qdrant checks

FastEmbed's Linux PR-mode suite passed 218 tests and skipped 23 under the upstream selection rules. Both additional canonical tests ran in Linux scheduled mode. They downloaded the pinned model into a fresh cache, compared text and image results against the original PyTorch FP32 values and removed the temporary cache. In a separate integration test, Qdrant 1.20.3 ranked 12 text documents and five page images in one collection. All 35 comparisons across seven queries matched the direct NumPy ordering. [Versions, commands and checksums](validation.json) · [FastEmbed integration](https://github.com/ai-babai/fastembed/tree/3d9c95173cdaa9008f3f501d0801ccb8ad6a3d6d)
