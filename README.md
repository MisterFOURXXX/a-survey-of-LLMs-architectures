# A Survey of LLM Architectures

> A reproducible research workbench for studying, fine-tuning, and evaluating modern Large Language Models (LLMs) across five architectural families: GPT-style dense decoders, Mixture-of-Experts (MoE), Hybrid SSM–Transformer, Large Reasoning Models (LRMs), and Small Language Models (SLMs). Every experiment is driven by YAML configuration, orchestrated through a modular Python package, and evaluated with intrinsic (perplexity) and extrinsic (ROUGE, BLEU, generation-strategy comparison) metrics.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.10%2B-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/transformers-4.57-yellow.svg)](https://huggingface.co/docs/transformers)
[![PEFT](https://img.shields.io/badge/peft-%3E%3D0.6-8a2be2.svg)](https://huggingface.co/docs/peft)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

---

## Abstract

This repository is a **reproducible research workbench** for studying, fine-tuning, and evaluating modern Large Language Models (LLMs) across **five architectural families**:

- **GPT-style dense decoders** (Pythia, GPT-2, Llama 3.1, Qwen 3)
- **Mixture-of-Experts (MoE) transformers** (Phi-3.5-MoE, DeepSeek-V2-Lite, Qwen1.5-MoE)
- **Hybrid SSM–Transformer models** (AI21 Jamba 2)
- **Large Reasoning Models (LRMs)** (Qwen3-Thinking, DeepSeek-R1-Distill, Phi-4-mini-reasoning)
- **Small Language Models (SLMs)** (Phi-3.5-mini, Gemma-3-1B, SmolLM3-3B)

Every experiment is driven by a YAML configuration, orchestrated through a single modular Python package, and evaluated with both intrinsic (perplexity) and extrinsic (ROUGE, BLEU, generation-strategy comparison) metrics. The codebase is intentionally small so that each architectural idea can be read end-to-end. The work is positioned as a **systems-level empirical survey of LLM architecture design**: rather than proposing a new model, it characterises the architectural primitives, the fine-tuning pipelines, and the evaluation behaviour of each family under a fixed data pipeline and a fixed evaluation protocol. The repository contributes:

* **Architectural taxonomy:** A mapping of architectural families to the specific design problems they solve.
* **Component documentation:** Detailed reference covering modern LLM components, including tokenizers, attention variants, positional encodings, normalization, and activation functions.
* **Unified implementation:** A consistent interface across `transformers` and `peft` that runs every architecture through the same fine-tuning and evaluation pipeline.
* **Reproducible engineering pipeline:** End-to-end reproducibility through YAML-driven orchestration, chat-template awareness, and a shared evaluation suite.

---

## Table of Contents

- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
  - [1.1 Motivation](#11-motivation)
  - [1.2 Objective and Research Gap](#12-objective-and-research-gap)
  - [1.3 Contributions](#13-contributions)
- [2. Foundations and Related Work](#2-foundations-and-related-work)
  - [2.1 Large Language Model (LLM)](#21-large-language-model-llm)
  - [2.2 LLMs Components](#22-llms-components)
    - [2.2.1 Tokenization](#221-tokenization)
    - [2.2.2 Attention Mechanisms](#222-attention-mechanisms)
    - [2.2.3 Positional Encodings](#223-positional-encodings)
    - [2.2.4 Architecture](#224-architecture)
    - [2.2.5 Normalization and Activation Functions](#225-normalization-and-activation-functions)
  - [2.3 LLMs Model Selection](#23-llms-model-selection)
  - [2.4 LLMs Suffix Syntax](#24-llms-suffix-syntax)
  - [2.5 Fine-Tuning LLMs](#25-fine-tuning-llms)
  - [2.6 HuggingFace API Parameters](#26-huggingface-api-parameters)
- [3. System Overview](#3-system-overview)
- [4. Methodology](#4-methodology)
  - [System Context](#system-context)
  - [4.1 Survey Methodology](#41-survey-methodology)
  - [4.2 Fixed Backbone and Fixed Data Pipeline](#42-fixed-backbone-and-fixed-data-pipeline)
  - [4.3 Cross-Family Benchmark Protocol](#43-cross-family-benchmark-protocol)
  - [4.4 Model Family Taxonomy](#44-model-family-taxonomy)
  - [4.5 Models Surveyed](#45-models-surveyed)
  - [4.6 Evaluation Metrics](#46-evaluation-metrics)
  - [4.7 Fine-Tuning Results](#47-fine-tuning-results)
  - [4.8 Evaluation Results](#48-evaluation-results)
  - [4.9 Generation-Strategy Comparison](#49-generation-strategy-comparison)
- [5. Repository Structure, Installation, Usage, Configuration, and Reproducibility](#5-repository-structure-installation-usage-configuration-and-reproducibility)
  - [5.1 Repository Structure](#51-repository-structure)
  - [5.2 Prerequisites](#52-prerequisites)
  - [5.3 Kaggle API Credentials](#53-kaggle-api-credentials)
  - [5.4 Environment Installation](#54-environment-installation)
  - [5.5 Data Preparation](#55-data-preparation)
  - [5.6 Running Experiments](#56-running-experiments)
  - [5.7 Configuration Reference](#57-configuration-reference)
  - [5.8 Reproducibility](#58-reproducibility)
- [6. Conclusion](#6-conclusion)
- [7. Ethics and Intended Use](#7-ethics-and-intended-use)
- [8. References](#8-references)
- [9. License](#9-license)
- [About](#about)

---

## 1. Introduction

This repository is a comprehensive tutorial and reproducible research workbench for understanding, fine-tuning, optimizing, and evaluating state-of-the-art Large Language Models (LLMs). The content explores the architectural foundations of modern language models, dives into various fine-tuning techniques, and implements hands-on experiments with different model families.

Large Language Models represent a paradigm shift in artificial intelligence, enabling machines to understand, generate, and manipulate human language with unprecedented sophistication. These models have evolved from simple pattern matchers to complex reasoning systems capable of handling diverse tasks across multiple domains.

The workbench covers:

- Deep dive into specific LLM model architectures and components of modern LLMs.
- Deep dive into different model families and specialized applications.
- Fundamental implementation of fine-tuning techniques on various pre-trained models.
- Fundamental optimization strategies.
- Evaluation of model performance using multiple metrics.

### 1.1 Motivation

Large Language Models have evolved from simple pattern matchers into complex reasoning systems spanning multiple architectural families, yet the architectural design space — dense decoders, Mixture-of-Experts, hybrid SSM–Transformer stacks, reasoning models, and small language models — is typically documented in isolation, with divergent implementations, tokenizers, and evaluation protocols. This makes it difficult to compare architectural primitives and fine-tuning pipelines on a common footing. This repository responds by providing a reproducible, YAML-driven workbench that runs every architectural family through the same data pipeline and evaluation suite so that differences in behaviour are attributable to the architectures themselves.

### 1.2 Objective and Research Gap

The objective is to **study, fine-tune, and evaluate modern LLM architectural families** under a fixed backbone, a fixed data pipeline, and a fixed evaluation protocol, and to make the entire survey reproducible through YAML-driven orchestration.

**Primary Objectives:**

- **Architectural Understanding:** Comprehension of core components in Transformer-based LLMs, including attention mechanisms, positional encodings, and normalization layers.
- **Model Selection:** Guidance on choosing appropriate models for specific NLP tasks based on architectural characteristics.
- **Fine-tuning Proficiency:** Mastery of multiple fine-tuning techniques, ranging from full parameter updates to parameter-efficient methods like LoRA and QLoRA.
- **Optimization Skills:** Implementation and comparison of various optimization strategies for efficient training.
- **Evaluation Competence:** Application of comprehensive evaluation metrics to assess model performance.

**Technical Objectives:**

- Implementation of data preprocessing pipelines for LLM training.
- Configuration and execution of fine-tuning for different model architectures.
- Optimization of training for memory efficiency and computational performance.
- Comparison of generation strategies and their impact on output quality.
- Analysis of model performance across multiple evaluation dimensions.

**Research Gap:** Existing LLM architecture references are either narrative summaries or isolated implementations that lack a shared data pipeline, shared evaluation protocol, and chat-template-aware tokenization. No unified workbench places dense decoders, MoE models, hybrid SSM–Transformer stacks, reasoning models, and small language models on the same fine-tuning and evaluation footing. This repository fills that gap with a modular, YAML-driven empirical survey whose outputs are directly comparable across families.

### 1.3 Contributions

1. A taxonomy of five architectural families mapped to the design problems they solve (knowledge density, throughput, long context, reasoning, edge deployment).
2. A documentation of modern LLM components — tokenizers, attention variants, positional encodings, normalization, and activation functions — with the trade-offs of each.
3. A unified implementation across `transformers` and `peft` that runs every architecture through the same fine-tuning and evaluation pipeline.
4. A shared data pipeline, chat-template-aware tokenization, and a common evaluation suite covering perplexity, ROUGE, BLEU, and five generation strategies.
5. A fully reproducible engineering pipeline: YAML-driven orchestration, deep-merged configuration inheritance, and a modular Python package.
6. An explicit attribution, licensing, and dual-use statement for the dataset, base models, and code.

---

## 2. Foundations and Related Work

### 2.1 Large Language Model (LLM)

A Large Language Model (LLM) is a type of Artificial Intelligence trained to understand, generate, and manipulate human language. These models are "large" in two senses: they are trained on massive datasets (nearly the entire public internet) and contain billions of internal mathematical connections, known as parameters.

**How do LLMs work?**

At their core, Large Language Models (LLMs) function as probabilistic inference engines based on the Transformer architecture. Unlike rule-based systems, an LLM does not possess conceptual understanding; rather, it performs autoregressive next-token prediction. By analyzing the statistical distributions within vast datasets, the model estimates the conditional probability of a subsequent unit of text given a specific input sequence.

The transition from raw human language to machine-generated output involves several distinct computational stages:

1. **Tokenization:** This is the initial preprocessing phase where discrete text is decomposed into tokens — the fundamental atomic units of the model. These units may represent whole words, sub-words, or individual characters, allowing the model to handle a diverse vocabulary and out-of-vocabulary terms efficiently.
2. **Vector Embedding:** Because neural networks cannot process raw text, tokens are mapped into a high-dimensional continuous vector space. These embeddings capture semantic and syntactic relationships, ensuring that tokens with similar contextual usage are mathematically proximal to one another.
3. **Self-Attention Mechanism:** This is the defining feature of the Transformer architecture. The attention mechanism allows the model to calculate the relevance of every token in a sequence relative to every other token. By utilizing Query (Q), Key (K), and Value (V) matrices, the model identifies long-range dependencies, enabling it to maintain context across extensive passages.
4. **Probabilistic Prediction:** In the final layer, the model applies a Softmax function across its entire vocabulary. This produces a probability distribution where the sum of all possible next tokens equals 1. The model then selects the most statistically probable token to append to the sequence, repeating this cycle until a termination condition is met.

**Modern LLMs**

Modern AI agents aren't powered by "one model to rule them all." Instead, developers mix and wire together different model types — each optimized for a specific job. This modular approach allows for smarter resource allocation, lower latency, and more reliable reasoning across complex workflows.

**The 8 Categories of LLMs**

- **GPT (General-Purpose Generative Pretrained Transformer):** This is the default "text-in to text-out" brain used for general reasoning, drafting, and synthesis. While it offers the strongest generalization and is easy to steer, it can often be overkill and expensive for simple, repetitive tasks. It serves as the primary engine for most open-ended conversational applications.
- **MoE (Mixture of Experts):** Designed for high throughput and scale, this architecture uses a "router" to activate only a few specific "expert" sub-networks for each token processed. This allows the model to have a massive effective parameter count without requiring the full compute cost for every step. It is the go-to "big-iron" upgrade when you need scale without crushing latency.
- **LRM (Large Reasoning Model):** Focused on multi-step reasoning, tool use, and Retrieval-Augmented Generation (RAG). These models utilize chain-of-thought processing and self-consistency checks to provide search-grounded, verifiable answers with citations. They are essential for complex technical queries where reliability is more important than speed.
- **VLM (Vision-Language Model):** These models interpret pixels and text simultaneously to understand screenshots, diagrams, and physical documents. They turn visual data into structured insights, making them ideal for processing invoices, navigating user interfaces, or analyzing product photos.
- **SLM (Small Language Model):** Optimized for on-device or edge computing, SLMs are fast, cheap, and private. They are perfect for fast control loops and local data governance where a 70B parameter model would be too slow or resource-intensive. They require tighter prompts but excel at narrow, well-defined tasks.
- **LAM (Large Action Model):** A LAM is specialized in turning language into concrete actions via tools and APIs. Whether it is booking a flight, creating a JIRA ticket, or querying a database, these models focus on executing real-world work through deterministic schemas and strict input validation.
- **HLM (Hierarchical Language Model):** This operates as a "planner–worker" stack where a high-level top model decomposes complex tasks into a list of sub-tasks. Specialist models then execute those individual steps. While it introduces orchestration complexity, it provides high transparency, modularity, and the ability to parallelize work.
- **LCM (Large Concept Model):** Instead of generating text immediately, an LCM maps inputs to interpretable concepts like specific skills, entities, or risk categories. This makes the AI's decision-making process auditable and controllable, allowing it to be easily grounded in Knowledge Graphs or strictly enforced safety policies.

### 2.2 LLMs Components

#### 2.2.1 Tokenization

In 2026, tokenization is no longer just "breaking words into pieces"; it is a highly engineered compression layer. As vocabularies expand to 128k or 256k entries, the efficiency of how text is mapped to integers directly determines the model's "effective" context length and reasoning speed.

**Byte-Pair Encoding (BPE) and Tiktoken**

BPE remains the industry standard, notably through the Tiktoken implementation. It iteratively merges the most frequent adjacent pairs of bytes into a single new token.

- **Large Vocabularies:** By using massive vocabularies (e.g., GPT-4o and Llama 3/4), models can represent entire technical terms (e.g., "photosynthesis") or common code snippets as a single integer. This reduces the total sequence length, allowing the model to "see" more text in its fixed context window.

**WordPiece and SentencePiece**

While BPE is common in decoder-only models, WordPiece (used by BERT/Gemma) and SentencePiece (used by Llama/T5) offer different advantages.

- **SentencePiece** is unique because it treats the input as a raw stream of characters — including spaces — which it treats as a special symbol (`_`). This removes the need for a language-specific "pre-tokenizer," making it the architecture of choice for truly global, multilingual models that handle languages like Japanese or Chinese where word boundaries aren't marked by spaces.

**Unigram Language Modeling**

Unlike BPE, which starts with characters and merges them, Unigram starts with a massive vocabulary and iteratively prunes the least useful tokens based on a probabilistic model.

- **The Benefit:** It provides multiple ways to tokenize a single sentence (subword regularization), which can be used during training to make the model more robust to spelling errors or different writing styles.

**Byte-level and Character-level Fallbacks**

To eliminate "out-of-vocabulary" errors, modern tokenizers use UTF-8 Byte Fallback. If a model encounters a rare emoji or an obscure mathematical symbol it doesn't recognize, it breaks that character down into its raw UTF-8 bytes. This ensures the model can process any possible input string without crashing or returning an `<unknown>` token.

**Visual and Multimodal Tokenization**

The 2026 generation of "Native Multimodal" models uses Visual Quantization (such as VQ-VAE or ViT patches).

- **Discrete Vision Tokens:** Images are sliced into small patches, and each patch is mapped to a "visual vocabulary" entry. To the model's internal Transformer, an image is simply a sequence of tokens, no different from a paragraph of text, enabling seamless cross-modal reasoning within a single unified latent space.

| Algorithm | Used by | Key Idea |
|---|---|---|
| Byte-Pair Encoding (BPE) | GPT-2, GPT-4 (Tiktoken), Llama 3, Qwen 3 | Iteratively merge the most frequent adjacent byte pairs. |
| WordPiece | BERT, Gemma | Similar to BPE but merges by likelihood rather than frequency. |
| SentencePiece / Unigram | Llama 2, T5, Gemma-3 | Operates on a raw character stream (`_` for space); supports subword regularization. |
| Tiktoken (large-vocab BPE) | GPT-4o (200k), Llama 3 (128k), Qwen 3 (152k), Gemma-3 (256k) | Whole technical terms → a single token; dramatically reduces sequence length. |
| UTF-8 Byte Fallback | All modern tokenizers | Guarantees no out-of-vocabulary tokens by falling back to raw bytes for rare codepoints. |

#### 2.2.2 Attention Mechanisms

The standard Multi-Head Attention (MHA) was the primary bottleneck of early models due to its quadratic scaling. Modern architectures utilize a suite of specialized mechanisms to handle massive contexts and noise reduction:

- **Grouped-Query Attention (GQA):** Used in Llama 3/4 and Mistral. It functions as a middle ground between MHA and Multi-Query Attention (MQA). By grouping multiple query heads to share a single Key-Value (KV) head, it drastically reduces the memory footprint of the KV Cache. This allows for significantly higher throughput and longer conversations without the performance degradation seen in MQA.
- **Differential Attention (Diff-Transformer):** A breakthrough from Microsoft Research that tackles "attention noise." Instead of a single softmax map, it calculates the difference between two separate attention maps. This subtraction cancels out irrelevant background noise, allowing the model to focus purely on the "signal," which significantly reduces hallucinations in long documents.
- **Ring Attention:** Designed for "near-infinite" context, Ring Attention distributes the attention calculation across a ring of multiple GPUs. By overlapping the communication of KV blocks with the computation of the next block, it allows models to process sequences of 100 million tokens or more, limited only by the number of devices in the cluster rather than individual GPU memory.
- **Dilated Attention (LongNet):** Inspired by dilated convolutions in vision, this mechanism expands the model's "attentive field" exponentially as the distance between tokens increases. It provides a logarithm dependency between tokens, enabling a 1 billion token context window while maintaining linear computational complexity.
- **Flash Attention-3:** A hardware-aware algorithm that optimizes how the GPU's SRAM and HBM interact. By using asynchronous execution and "warpshaping" strategies, it eliminates memory-bound bottlenecks, making the `O(N²)` calculation so fast that context windows of 128k to 1M tokens become standard even on consumer-grade hardware.
- **Sliding Window Attention (SWA):** Rather than attending to every token in a document, each layer only "sees" a fixed-size window of nearby tokens. Because these windows are stacked across layers, the model develops a "receptive field" that covers the entire sequence, reducing complexity from `O(N²)` to `O(N)`.
- **Multi-Head Latent Attention (MLA):** Popularized by the DeepSeek-V3 series, MLA uses low-rank joint compression for the KV cache. It compresses the Key and Value vectors into a latent space, allowing the model to maintain the representational power of many heads while requiring only a fraction of the memory traditionally needed to store the conversation history.

| Variant | Where used | Trade-off |
|---|---|---|
| Grouped-Query Attention (GQA) | Llama 3.1, Qwen 3, Falcon 3, Phi-3.5, SmolLM3, Gemma 3 | Multiple Query heads share one KV head → ~8× smaller KV cache, near-identical quality. |
| Multi-Head Latent Attention (MLA) | DeepSeek-V2-Lite, DeepSeek-R1 | Compress K and V into a low-rank latent vector; up-project at inference. |
| Sliding Window Attention (SWA) | Mistral, Ministral 3, Falcon | Each token attends to a fixed window of the past; receptive field grows with depth. |
| Flash Attention-3 | All 8B+ training runs | IO-aware kernel; makes attention ~2–4× faster on Ampere/Hopper. |
| Ring / Dilated Attention | Reference-only | Distributes attention across GPUs or expands the field exponentially for 1M+ contexts. |

#### 2.2.3 Positional Encodings

Positional encodings are the "GPS" of a Large Language Model. Because the Transformer architecture processes all words in a sequence simultaneously (parallelization), it has no inherent sense of order. Without these encodings, a model would see "The dog bit the man" and "The man bit the dog" as identical sets of words. Detailed breakdown of the primary positional encoding strategies used in modern LLMs:

**1. Absolute Positional Encodings**

These methods assign a unique, fixed vector to every specific index (e.g., position 1, position 2).

- **Sinusoidal (Fixed) Encodings:** Used in the original 2017 Transformer. It uses sine and cosine functions of different frequencies to create a unique signature for each position.
  - **Pros:** Requires no extra parameters; can theoretically handle sequences longer than those seen during training.
  - **Cons:** Struggles to capture complex relative relationships between tokens.
- **Learned Encodings:** Used in models like BERT and GPT-2. Instead of a formula, the model has a dedicated "lookup table" of embeddings for each position (up to a maximum limit, like 512 or 2048) that it optimizes during training.
  - **Pros:** Can learn the most "useful" representation for a specific dataset.
  - **Cons:** Hard-coded limit; the model cannot process a single token beyond the maximum position it was trained on.

**2. Relative Positional Encodings**

Rather than focusing on where a token is in the sentence, these focus on how far tokens are from each other.

- **ALiBi (Attention with Linear Biases):** Popularized by the MPT and Bloom models. It doesn't add vectors to the embeddings. Instead, it penalizes the attention score between two tokens based on their distance — the further apart they are, the lower the bias.
  - **Pros:** Incredible extrapolation; a model trained on 2k tokens can often work on 8k or more without retraining.
- **T5 Relative Bias:** Used in Google's T5 model. It learns a specific scalar bias for different "buckets" of distances (e.g., "1 token away," "2–4 tokens away," etc.).

**3. Rotary Positional Embeddings (RoPE)**

The current industry standard for state-of-the-art models like Llama 3, PaLM, and Mistral.

- **Mechanism:** RoPE treats token representations as pairs of coordinates in a high-dimensional space and "rotates" them. The amount of rotation depends on the token's position. When the model calculates attention, the dot product between two tokens naturally captures their relative distance through the angle between them.
- **Scaling (Long Context):** RoPE is highly compatible with "Linear Scaling" and YaRN (Yet another RoPE extension), allowing developers to "stretch" the rotation angles to expand context windows from 4k to 128k or even 1M tokens with minimal fine-tuning.

**4. Contextual & Advanced Encodings (The Frontier)**

Newer methods aim to make "position" more than just a number.

- **CoPE (Contextual Position Encoding):** A 2024 advancement from Meta. Instead of counting tokens (1, 2, 3...), CoPE allows the model to "count" based on context. For example, it can learn to attend to the "2nd previous sentence" or the "3rd previous code function," regardless of how many tokens are in between.
- **NoPE:** Some research suggests that with specific training (like in the C4 dataset), models can actually learn implicit positional logic without any explicit encoding at all, though this is not yet the standard for large-scale production models.

| Family | Example | Note |
|---|---|---|
| Sinusoidal (fixed) | Original 2017 Transformer | No parameters; poor relative reasoning. |
| Learned absolute | GPT-2 | Lookup table; hard-coded max length. |
| ALiBi | MPT, Bloom | Distance-based penalty; excellent extrapolation. |
| RoPE (Rotary) | Llama 3, Qwen 3, Falcon 3, Phi-3.5, Gemma 3 | Rotates Q/K vectors by position-dependent angles; current industry standard. |
| RoPE + YaRN / LongRoPE | Llama 3.1 (128k), Phi-3.5 (128k) | "Stretch" rotation angles to expand context with minimal fine-tuning. |
| CoPE (contextual) | Research frontier | Counts by semantic units (e.g. "2nd previous sentence"). |

#### 2.2.4 Architecture

In early 2026, the landscape of Large Language Model (LLM) design has matured into a diverse ecosystem of specialized primitives. Developers no longer rely on raw scaling alone; instead, they utilize a sophisticated array of architectural families to navigate the trade-offs between "reasoning density," memory bandwidth, and the quadratic costs of long-sequence processing.

**Dense Transformers (The Baseline)**

The classic decoder-only Transformer remains the foundation for mid-sized models (7B–70B parameters) where maximum knowledge density is required. In this setup, every input token activates every parameter in the network, ensuring predictable scaling and high-quality reasoning.

- **The Components:** Modern dense stacks use RMSNorm or LayerNorm variants for numerical stability during training and SwiGLU/GeGLU activations in the feed-forward blocks to capture non-linear relationships more effectively.
- **Positioning:** Instead of fixed sine waves, these models use Rotary Positional Embeddings (RoPE) or ALiBi, allowing the model to understand the relative distance between words, which is crucial for maintaining coherence in long documents.
- **Examples:** Llama 3.1/4 (Meta), Gemma 3 (Google), and Qwen 2.5 (Alibaba).

**Mixture-of-Experts (MoE)**

MoE has become the dominant paradigm for frontier-class models reaching into the trillions of parameters. Instead of a single massive feed-forward layer, MoE uses a "sparse" architecture containing many parallel sub-networks called "experts."

- **How it Works:** A lightweight Gating Network (Router) evaluates each token and directs it to only a few specific experts (usually 1 to 8). This allows a model to have a massive "brain" (total parameters) while only spending the compute power of a much smaller model (active parameters) for each word generated.
- **Trade-offs:** While MoE offers incredible throughput, it requires sophisticated load-balancing to prevent "router collapse" (where one expert gets overworked while others sit idle) and carries a larger memory footprint, as the entire expert suite must be available in VRAM.
- **Examples:** DeepSeek-V3, Mixtral 8x22B, and Grok-3.

**State-Space Models (SSMs) and Mamba**

Introduced as a challenge to the "Attention" bottleneck, Mamba-family models replace the standard self-attention mechanism with Selective Scanning. This allows the model to process sequences with linear-time complexity (`O(N)`) rather than the squared complexity (`O(N²)`) of Transformers.

- **The "State" Advantage:** These models maintain a compressed internal state that is updated sequentially, making them incredibly efficient for ultra-long contexts (100k to 1M+ tokens).
- **Evolution:** Early SSMs struggled with precise data retrieval, but by 2026, improved selective mechanisms have allowed them to rival Transformers in reasoning while using a fraction of the memory for long-form generation.
- **Examples:** Jamba 1.5 (AI21 Labs) and Falcon Mamba.

**Diffusion Transformers (DiT) for Text and Multimodality**

Originally designed for image generation, the Diffusion Transformer (DiT) architecture is increasingly used for LLMs that must handle multimodal inputs (video, audio, text) within a single unified latent space.

- **The Architecture:** These models treat text generation as a denoising process. By using a Transformer backbone to predict noise levels, they offer smoother transitions in creative writing and better integration with visual data.
- **Scaling:** DiT scales exceptionally well with compute, making it a favorite for models that power generative video and world simulators.
- **Examples:** Sora-v2 (OpenAI) and Llama-Gen (Meta).

**Retentive Networks (RetNet)**

RetNet is a strong competitor to both Transformers and SSMs, marketed as "The Successor to Transformers." It utilizes a Multi-Scale Retention mechanism that can operate in three modes: parallel (for fast training), recurrent (for efficient inference), and chunkwise (for long-form processing).

- **The Mechanism:** It avoids the `O(N²)` cost by using a decaying retention score that naturally forgets older, less relevant information while keeping a sharp focus on recent context.
- **Inference Speed:** RetNet offers significantly higher throughput than Transformers because it doesn't require a traditional, massive KV cache to function.
- **Examples:** Research models from Microsoft and specialized "Edge LLMs."

**Hybrid Architectures**

The most promising frontier in 2026 is the hybrid approach, which interleaves different layer types to neutralize the weaknesses of individual architectures. By combining Attention, MoE, and SSM layers, developers create models that are "jacks of all trades."

- **The Synergy:** Attention excels at global reasoning and precise retrieval; MoE provides cheap parameter scaling for vast knowledge; and SSMs/Mamba layers provide memory efficiency for massive context windows.
- **Implementation:** A model might use one Attention layer for every three Mamba layers, ensuring the model can "look back" precisely while maintaining high-speed streaming capabilities.
- **Examples:** DeepSeek-V3 (MoE + Dense), Jamba (Transformer + Mamba + MoE), and Qwen 3 experimental hybrids.

#### 2.2.5 Normalization and Activation Functions

**Normalization**

Normalization acts as the model's "internal thermostat," ensuring that signal values do not explode or vanish as they pass through hundreds of layers.

- **RMSNorm (Root Mean Square Layer Normalization):** Now the universal standard for models like Llama 3, GQA-based hybrids, and DeepSeek. Unlike traditional LayerNorm, it skips the "mean-centering" step and only scales the input by the root mean square of its elements.
  - **Architecture Benefit:** It provides a 10%–40% speedup in the normalization phase because it avoids the overhead of calculating the mean. It assumes that the "offset" (mean) of the data is less important than its "scale" (variance) for stabilizing gradients.
- **DeepNorm:** Developed to solve the "Deep Transformer" problem where models with 100+ layers become unstable. It modifies the initialization and residual connections, scaling the identity branch differently than the sub-layer branch.
  - **Architecture Benefit:** It allows models to scale to extreme depths (e.g., 200–400 layers) without requiring the complex hyperparameter tuning usually needed to prevent training collapse.
- **LayerNorm (Standard):** Still found in some older GPT-style architectures. It normalizes across the feature dimension and includes a "bias" term. In 2026, it is largely considered legacy for frontier LLMs due to higher computational overhead compared to RMSNorm.
- **Query-Key Normalization (QK Norm):** A specialized technique where normalization is applied specifically to the Query and Key vectors inside the attention head.
  - **Architecture Benefit:** It prevents "attention sinks" and numerical instability in very high-dimensional models, ensuring that the dot-product results don't exceed the precision limits of FP16 or BF16 formats.

**Activation Functions**

Activation functions are the "gates" that decide which information is important enough to pass to the next layer. Modern functions are "gated," meaning they use one part of the input to decide how much of the other part to let through.

- **SwiGLU (Swish-Gated Linear Unit):** The 2026 gold standard for feed-forward networks (FFN). It is a hybrid of the Swish function and the Gated Linear Unit.
  - **Architecture Benefit:** Instead of a simple "on/off" switch like ReLU, SwiGLU uses two separate linear layers that are multiplied together. This provides a smoother gradient and more "expressive power," allowing the model to learn subtle nuances in logic and coding.
- **GeGLU (Gaussian Error Gated Linear Unit):** A variant of the GELU activation used in many Google-originated models like PaLM and Gemini.
  - **Architecture Benefit:** It approximates the Gaussian cumulative distribution function. Like SwiGLU, it is a gated unit, but it utilizes the Gaussian error function to "soften" the activation, which has been shown to improve performance in reasoning-heavy tasks.
- **GELU (Gaussian Error Linear Unit):** The successor to ReLU used in early GPT-3/4 models. It weights inputs by their percentile rather than just zeroing out negative values.
  - **Architecture Benefit:** It allows a small amount of "negative signal" to pass through, which helps prevent "dead neurons" (where parts of the model stop learning entirely during training).
- **ReLU (Rectified Linear Unit):** The classic `f(x) = max(0, x)` function. In 2026, it is almost exclusively used in tiny "edge" models or older research benchmarks because it lacks the sophistication required for complex language understanding at scale.

### 2.3 LLMs Model Selection

**NLP Tasks and LLMs**

**1. Text Summarization (Long-Context Specialists)**

Summarization requires a model that can ingest massive amounts of data without suffering from "middle-of-the-document" forgetfulness, a phenomenon known as the "lost in the middle" problem.

- **Jamba 1.5/2.0 (AI21 Labs):** A hybrid architecture that interleaves Transformer layers with Mamba (SSM) layers. This allows for linear-time complexity `O(N)`, meaning it can summarize a 500-page document with the same efficiency a standard model uses for a few pages.
- **Claude 4 (Anthropic):** Utilizing ALiBi and RoPE positional encodings, Claude is optimized for "high-fidelity retrieval." It is excellent for creative or executive summaries where the "tone" of the original text must be preserved.
- **Gemini 1.5 Pro:** Its Ring Attention mechanism allows it to process up to 2 million tokens, making it the only choice for summarizing entire video series or massive technical repositories in a single pass.

**2. Language Translation (Multilingual & Sparse Models)**

Effective translation requires a massive "world knowledge" base and a tokenizer that treats all languages equally.

- **DeepSeek-V3:** A Mixture-of-Experts (MoE) model that excels at high-speed translation. It uses Multi-Head Latent Attention (MLA) to reduce memory costs while maintaining trillion-parameter performance across 100+ languages.
- **Qwen 3 (Alibaba):** The dominant model for Eastern linguistic nuances. Its architecture is optimized with RMSNorm and a massive multilingual training set, specifically excelling in the transition between high-context languages like Mandarin and low-context languages like English.

**3. Chatbots & Conversational AI (High-Throughput Models)**

Chatbots require low latency and efficient handling of the "KV Cache" to remember long conversations without crashing the server or increasing cost-per-query.

- **GPT-4o / GPT-5 (OpenAI):** A native multimodal model. Its breakthrough is a Unified Latent Space, allowing it to process text, audio, and vision simultaneously. This makes it the premier choice for human-like, real-time voice and vision-integrated chatbots.
- **Llama 4 (Meta):** The industry standard for self-hosted chat. Because it utilizes Grouped-Query Attention (GQA), the memory required to store conversation history is slashed, allowing a single GPU to serve dozens of concurrent users.

**4. Information Extraction & Topic Modeling**

These tasks require a model to strictly adhere to logical structures (like JSON or SQL) and identify latent themes in messy, unstructured data.

- **Mistral Large 3:** Known for its "instruction-following" precision. It uses a refined SwiGLU activation setup that excels at identifying entities (names, dates, prices) and extracting them into structured formats without "hallucinating" extra data.
- **BERTopic-LLM (Hybrid):** For topic modeling, developers now use a hybrid approach: an encoder model (like RoBERTa-v2) to create embeddings, and a generative model (like Llama 4) to label the discovered clusters with natural language names.

**5. Text Classification & Sentiment Analysis**

Classification is a "discriminative" task that is now handled most efficiently by small-language models (SLMs) or "Distilled" models that minimize latency.

- **Phi-4 (Microsoft):** A tiny but mighty model (under 4B parameters) trained on "textbook-quality" synthetic data. It is the gold standard for high-volume sentiment analysis, spam detection, and intent classification on local or edge hardware.
- **Gemma 3 (Google):** Built on the same technical foundations as Gemini, this model is optimized for on-device execution, ensuring that sensitive data used for classification (like internal company emails) never leaves the local machine.

**6. Question Answering (QA) & RAG (Retrieval-Augmented Generation)**

Modern QA models focus on "grounding" their answers in external evidence to prevent hallucinations.

- **Perplexity-Sonar (Online LLMs):** These are specialized models optimized for searching the live web. They use Cross-Attention mechanisms to compare their internal knowledge against real-time search results, citing sources with high precision.
- **Command R+ (Cohere):** Specifically designed for RAG workflows. It has a high "Contextual Precision" score, meaning it excels at ignoring irrelevant data in a search result and focusing only on the snippets that answer the user's query.

**7. Natural Language Inference (NLI) & Formal Logic**

NLI involves determining if one sentence logically follows from another (entailment, contradiction, or neutral).

- **DeepSeek-R1 / o1-series:** These use "Chain of Thought" (CoT) reinforcement learning. They are the best for tasks where the model must "verify" its own logic before providing an answer, making them ideal for legal reasoning or software bug detection.

**8. Text-to-SQL & Code Generation**

These models treat natural language as a prompt to generate rigid, executable syntax.

- **StarCoder 3:** A model trained almost exclusively on code and technical documentation. It uses Fill-In-the-Middle (FIM) capabilities, allowing it to complete code in the middle of a file by looking at both the code above and below the cursor.

### 2.4 LLMs Suffix Syntax

Understanding this "suffix syntax" is essential to knowing whether a model will fit on your hardware, how it will behave in a chat, and which architectural breakthroughs it utilizes.

**1. The Llama & Meta Collection**

In the Meta ecosystem, the suffix indicates the scale of the "brain" and its specialized protective layers.

- **Model Size (1B, 3B, 8B, 11B, 70B, 405B):** The number represents parameters in billions (`10^9`).
  - **1B – 3B:** "Mobile/Edge" versions. Optimized for on-device processing (phones/tablets).
  - **8B – 11B:** "Small/Workstation" versions. The 11B variant often includes Vision capabilities. These run on high-end consumer GPUs (RTX 4090/5090).
  - **70B:** "Medium/Pro" version. The balanced choice for enterprise-grade reasoning.
  - **405B:** "Flagship/Frontier" version. Meta's most powerful model, requiring massive computing clusters.
- **Model Type (Base vs. Instruct):**
  - **-Base / No Suffix:** The raw "Next-Token Predictor." Trained to complete patterns but lacks social conditioning; it may repeat questions rather than answering them.
  - **-Instruct:** The "Agentic" version. Refined via SFT and RLHF, it is designed to follow commands and behave as a helpful assistant.
- **Safety & Capability Suffixes:**
  - **-Llama-Guard:** A "Classifier" model acting as a digital bouncer to detect toxic, biased, or dangerous content.
  - **-Prompt-Guard:** A tiny 86M parameter model designed to intercept "Prompt Injections" and jailbreak attempts.
  - **-Vision:** Indicates the model is multimodal, capable of processing image inputs alongside text.

**2. The GPT & OpenAI Series**

OpenAI uses suffixes to denote specific optimization paths, ranging from all-purpose models to high-speed thinkers.

- **Model Flavors:**
  - **-o (Omni):** A native multimodal model handling text, audio, and vision in a single unified space.
  - **-turbo:** Versions optimized for significantly lower latency and higher throughput.
  - **-mini:** A smaller, cost-efficient version with high "reasoning density" for its scale.
- **Reasoning & Snapshots:**
  - **-o1 / -o3:** Reasoning models using Chain-of-Thought (CoT). They "think" before generating an answer to verify logic.
  - **Date-Based Snapshots (e.g., -2024-08-06):** Allows developers to lock in a specific version to ensure "Output Stability" and prevent software breakage during updates.

**3. The DeepSeek Series**

DeepSeek suffixes describe how "thinking" was achieved and how the architecture manages parameter efficiency.

- **Reasoning Core:**
  - **-Zero:** The "Raw RL" version. Trained without human examples, it "thinks out loud" in a raw, highly intelligent, yet sometimes chaotic way.
  - **-Distill:** Identifies a "Student" model. A smaller architecture (like Llama or Qwen) taught to mimic the logic of the massive DeepSeek-R1 (685B).
- **Efficiency & Architecture:**
  - **-MoE (Mixture of Experts):** A "Sparse" model that only activates a fraction of its parameters (e.g., 21B out of 236B) per task for extreme speed.
  - **-MLA (Multi-Head Latent Attention):** A 2026-standard suffix for massive memory savings in long conversations.
  - **-V2.5 / -V3:** Mid-gen upgrades that merge specialized coding and chat branches into one unified weights file.

**4. The Qwen & Alibaba Series**

Qwen models are highly optimized for technical tasks, mathematics, and Eastern linguistic nuances.

- **Domain Specialists:**
  - **-Coder:** Specifically fine-tuned on vast repositories of code; optimized for software engineering.
  - **-Math:** Optimized for solving complex equations and generating high-quality LaTeX output.
- **Generational Suffixes:**
  - **-Qwen3:** The latest 2026 architecture utilizing advanced attention mechanisms to reduce KV Cache memory requirements.

**5. The Phi & Gemma Collections**

Microsoft and Google focus on "Smarter, not Bigger," targeting high performance in compact sizes.

- **Phi & Gemma Types:**
  - **Phi-4:** Trained on "synthetic textbooks," allowing a 3B model to rival the logic of much larger 70B models.
  - **-it (Instruction Tuned):** The Google/Gemma equivalent of "Instruct."
  - **-pt (Pre-trained):** The Google/Gemma equivalent of "Base."
- **Framework Suffixes:**
  - **-pytorch / -keras / -jax:** Indicates which specific software library the model is formatted for.

**6. Quantization & Performance**

These suffixes describe how a model was "shrunk" to fit into specific VRAM or RAM limits.

- **Mathematical Precision:**
  - **-BF16 / -FP16:** Uses precision; high quality but requires maximum memory.
  - **-FP8 / -INT8:** Uses 8-bit math to halve memory usage with negligible quality loss.
  - **-Q4_K_M / -int4:** 4-bit quantization, shrinking the model by roughly 70–75 percent for consumer hardware.
- **Library & Method:**
  - **-GGUF:** Designed for llama.cpp and Ollama; optimized for CPU and Apple Silicon.
  - **-AWQ / -GPTQ:** Standardized formats for high-speed NVIDIA GPU cloud deployment.
  - **-QAT (Quantization Aware Training):** A premium version where the model was "born small," retaining higher intelligence than models shrunk after training.

**7. BERT & Encoder Suffixes**

BERT models focus on "reading" and "understanding" rather than generating text.

- **-cased vs. -uncased:** "Cased" distinguishes between "Apple" (company) and "apple" (fruit); "Uncased" treats everything as lowercase for robustness.
- **-WWM (Whole Word Masking):** An advanced training technique where the model hides entire words rather than fragments, boosting context accuracy.

### 2.5 Fine-Tuning LLMs

Fine-tuning a Large Language Model (LLM) is the process of taking a "pre-trained" model (which has already learned general language, grammar, and facts from the internet) and training it further on a specific, smaller dataset.

**Types of Fine-Tuning**

- **Supervised Fine-Tuning (SFT):** This is the fundamental "bridge" from a base model to an assistant. It uses curated datasets of Prompt-Response pairs. The model learns to map specific input patterns to a structured output format, establishing the "personality" and baseline reliability of the AI.
- **Instruction Tuning:** A specialized form of SFT that uses high-diversity datasets (like Dolly or Alpaca) to teach the model how to follow commands. Instead of just "knowing facts," the model learns to execute tasks like summarization, brainstorming, or creative writing across a wide variety of topics.
- **Self-Supervised Fine-Tuning (SSFT):** In this method, the model acts as its own teacher. It is often used to improve reasoning capabilities. The model generates multiple solutions to a problem, evaluates them (sometimes using an external tool like a Python interpreter or a logical verifier), and then fine-tunes itself only on the successful "chains of thought." This is a key part of how "reasoning models" like DeepSeek-R1 are developed.
- **Semi-Supervised Fine-Tuning:** This approach combines a small amount of high-quality labeled data with a large amount of unlabeled data. The model uses the labeled data to learn the task format, then "pseudo-labels" the unlabeled data by predicting what the response should be. After filtering for high-confidence predictions, the model is trained on both the real and predicted labels.
- **Domain Adaptation (Continual Pre-training):** This involves training the model on a massive corpus of raw, unlabeled text from a specific field (e.g., legal case law or medical research). Unlike SFT, there are no questions or answers; the model simply learns the "language," vocabulary, and deep statistical patterns of that industry.
- **Alignment (RLHF & DPO):** These are "preference-based" types of tuning used after SFT to refine behavior.
  - **RLHF (Reinforcement Learning from Human Feedback):** Uses a separate "Reward Model" that mimics human judgment to score the LLM's answers, pushing it toward outputs that humans rank as more helpful.
  - **DPO (Direct Preference Optimization):** A more efficient alternative that directly optimizes the LLM to choose the "Better" answer over the "Worse" answer in a dataset of paired choices, skipping the need for a separate reward model.
- **Task-Specific Fine-Tuning:** The most narrow form of tuning, where the model is optimized for a single, repetitive output, such as converting natural language into SQL queries or extracting specific entities from medical prescriptions.
- **Multimodal Fine-Tuning:** A specialized type where a model is trained on pairs of different data types, such as Image-Text or Audio-Text. This allows the model to "see" or "hear" by learning to align visual/auditory tokens with language tokens.

**Ways to Fine-Tune LLMs**

There are several strategies for fine-tuning, ranging from updating the entire model to only touching a tiny fraction of it:

- **Full Fine-Tuning:** In this method, every single parameter in the model is updated. While it is highly accurate, it is extremely expensive in terms of VRAM and compute, often requiring industrial-grade hardware clusters. This method is best for massive domain shifts, such as teaching a general model to become a specialized legal or medical expert. However, it risks **Catastrophic Forgetting**, where the model loses its general reasoning abilities while trying to master the new task.
- **Parameter-Efficient Fine-Tuning (PEFT):** These methods are the industry standard for most users because they are fast and resource-light. Instead of training the whole model, you only train a small "adapter" or a subset of layers.
  - **LoRA (Low-Rank Adaptation):** You inject small, trainable mathematical matrices into the Transformer layers. The original model weights remain frozen, and only these tiny matrices are updated.
  - **QLoRA:** A step further where the base model is quantized (compressed) to 4-bit, and LoRA is applied on top. This allows you to fine-tune a massive model (like Llama 70B) on a single consumer GPU.
  - **IA3 (Infused Adapter by Inhibiting and Amplifying Inner Activations):** A method that scales inner activations by learned vectors, achieving efficiency even greater than LoRA for certain tasks.
- **Additive Tuning (Prompt Tuning and Prefix Tuning):** Instead of changing the model's weights, these methods focus on the input space.
  - **Prompt Tuning:** You keep the model frozen and learn a "soft prompt" — a series of continuous vectors that act as a virtual prefix to your input.
  - **Prefix Tuning:** Similar to prompt tuning, but it prepends trainable parameters to every layer of the transformer architecture, not just the input layer, providing more steering power.
- **Adapter-Based Tuning:** This involves inserting small bottleneck layers (adapters) between existing layers of the pre-trained model. Only these new layers are trained. It allows for "modular" AI, where you can swap different adapters onto the same base model to perform different tasks.
- **Preference Alignment (RLHF and DPO):** Once a model has been fine-tuned on instructions, it often undergoes an alignment phase to match human preferences.
  - **RLHF (Reinforcement Learning from Human Feedback):** This uses a separate Reward Model to score LLM outputs, utilizing PPO (Proximal Policy Optimization) to adjust the LLM's behavior toward safer or more helpful responses.
  - **DPO (Direct Preference Optimization):** A more recent alternative to RLHF that eliminates the need for a separate reward model. DPO directly optimizes the model using a binary cross-entropy loss on a dataset of "preferred" vs. "rejected" responses, making the alignment process more stable and computationally efficient.

**Fine-Tune LLMs Implementation Framework**

When you are ready to write code, your choice of framework determines your level of control — from high-level automation to low-level tensor manipulation. Choosing a framework depends on whether you want "push-button" simplicity or "from-scratch" control.

- **Hugging Face Trainer API (The Industry Standard):** The Trainer and SFTTrainer (from the TRL library) are the most popular ways to fine-tune. This method sits on top of PyTorch but automates the "boring" parts like manual gradient clipping, device placement, and logging. It is designed specifically for supervised fine-tuning and handles data formatting and "packing" (combining short samples) automatically to save GPU time.
- **Native PyTorch (Maximum Control):** This is the "manual" way to fine-tune, providing total control over the training process. You write the manual training loop, define your own optimizer (like AdamW), and handle backpropagation yourself. This is essential for researchers who are inventing new loss functions or need to implement custom sharding techniques like FSDP (Fully Sharded Data Parallel).
- **Keras and TensorFlow (Modular Simplicity):** Using Keras 3 or KerasHub, you can load models like Gemma or Llama as standard Keras layers. This allows you to use the familiar compile and fit syntax. It is a great choice for developers who want to integrate LLMs into a larger TensorFlow production pipeline or leverage TPU (Tensor Processing Unit) acceleration.
- **Efficiency-First Frameworks (Unsloth & Axolotl):**
  - **Unsloth:** A specialized wrapper that manually rewrites the mathematical kernels of the model. It can make fine-tuning up to 2x faster and use 70% less memory than standard PyTorch.
  - **Axolotl:** A configuration-based framework where you define your model and parameters in a simple YAML file. It handles the backend complexities for you, making it excellent for reproducible and scalable training runs.
- **Llama-Factory:** A comprehensive, user-friendly framework that offers a "no-code" web interface (Gradio) to manage the entire fine-tuning process.
- **DeepSpeed:** A Microsoft library designed for high-end users who need to perform massive-scale full fine-tuning across many GPUs.

### 2.6 HuggingFace API Parameters

#### 2.6.1 Tokenizer Parameters

The tokenizer converts text into numbers. If configured incorrectly, the model will output gibberish. The tokenizer loader accepts the following parameters:

- **Model path or name**
  - **Input:** String (matches the model path on the HuggingFace website).
  - **Function:** Loads the specific vocabulary and merge rules for the model.
  - **Result:** Ensures the numbers (tokens) sent to the model align with what it was originally trained on.
- **Fast tokenizer flag**
  - **Input:** Boolean (True, False).
  - **Function:** Uses a Rust-based "Fast" tokenizer implementation.
  - **Result:** Significantly speeds up the tokenization of large datasets. Almost always set to True.
- **Padding side**
  - **Input:** String ("left", "right").
  - **Function:** Determines where the "padding" tokens are added to make sentences the same length.
  - **Result:** For Causal LLMs (text generation), you must use "left" during inference, but "right" is often used for training with the TRL supervised fine-tuning trainer.
- **EOS / BOS token flags**
  - **Input:** Boolean (True, False).
  - **Function:** Automatically adds "End of Sentence" or "Beginning of Sentence" markers.
  - **Result:** Vital for fine-tuning. If the model doesn't learn when to stop (EOS), it will generate endless loops of text.
- **Truncation flag**
  - **Input:** Boolean (True, False).
  - **Function:** Cuts off sequences that are longer than the model's max context window.
  - **Result:** Prevents memory errors when a specific document in your dataset is too long for the model to handle.

#### 2.6.2 Model Loading Parameters

The causal language model loader accepts parameters that dictate the "physical" state of the model on your hardware.

- **Model path or name**
  - **Input:** String (e.g., `"meta-llama/Llama-3-8b"`, `"./local_model_folder/"`).
  - **Function:** The unique identifier or path to the model weights.
  - **Result:** Points the library to the specific architecture and weights to download or load.
- **Device map**
  - **Input:** String ("auto", "balanced") or Dict (mapping layers to specific GPUs).
  - **Function:** Dictates which parts of the model go to which GPU/CPU.
  - **Result:** Setting this to "auto" automatically handles "Model Parallelism," splitting the model across multiple GPUs if one isn't large enough.
- **Quantization config**
  - **Input:** A bits-and-bytes configuration object.
  - **Function:** Configures 4-bit or 8-bit loading (QLoRA).
  - **Result:** Drastically reduces VRAM usage. For example, loading an 8B model in 4-bit requires ~5GB of VRAM instead of 16GB.
- **Torch dtype**
  - **Input:** `torch.dtype` (e.g., `torch.float16`, `torch.bfloat16`, `"auto"`).
  - **Function:** Sets the precision of the weights.
  - **Result:** `bfloat16` is preferred for modern GPUs to maintain numerical stability during fine-tuning.
- **Trust remote code**
  - **Input:** Boolean (True, False).
  - **Function:** Allows the execution of custom modeling code provided by the model author on the Hub.
  - **Result:** Required for many new architectures (like Falcon or Phi) that haven't been merged into the core Transformers library yet.
- **Attention implementation**
  - **Input:** String ("eager", "sdpa", "flash_attention_2").
  - **Function:** Chooses the mathematical engine for the Attention mechanism.
  - **Result:** `"flash_attention_2"` is significantly faster and more memory-efficient but requires specific hardware (A100, H100, RTX 30/40 series).
- **Low CPU memory usage**
  - **Input:** Boolean (True, False).
  - **Function:** Changes how the model is initialized to avoid using 2x the model size in CPU RAM.
  - **Result:** Prevents system crashes (OOM) during the initial loading phase.

#### 2.6.3 Fine Tuning Parameters

The training-arguments object defines the execution logic of the fine-tuning process. Because LLMs are computationally heavy, these parameters are the difference between a successful training run and a "CUDA Out of Memory" (OOM) error. Here is a breakdown of the primary training arguments grouped by their functional impact.

**1. Hardware & Memory Efficiency**

These parameters dictate how the model interacts with your GPU.

- **Per-device train batch size**
  - **Input:** Integer (e.g., 1, 4, 8).
  - **Function:** The number of training examples processed simultaneously on a single GPU.
  - **Result:** Higher values result in more stable gradient updates and faster training but require significantly more VRAM. For 7B models on 24GB GPUs, this is often set to 1 or 2.
- **Gradient accumulation steps**
  - **Input:** Integer (e.g., 4, 8, 16).
  - **Function:** The number of steps to accumulate gradients before performing a single weight update.
  - **Result:** This allows you to simulate a large Global Batch Size without needing a massive GPU (`Effective Batch Size = per_device_train_batch_size × gradient_accumulation_steps × num_gpus`).
- **Gradient checkpointing**
  - **Input:** Boolean (True, False).
  - **Function:** Re-computes activations during the backward pass instead of storing them all in memory.
  - **Result:** Reduces VRAM usage by 30–50% at the cost of roughly 20% slower training speed. Essential for fine-tuning models larger than 7B on consumer hardware.
- **FP16 or BF16 flag**
  - **Input:** Boolean (True, False).
  - **Function:** Enables Mixed Precision training. BF16 (BFloat16) is the 2026 industry standard for LLMs.
  - **Result:** Halves memory usage and speeds up training. BF16 is preferred over FP16 because it has a wider dynamic range, preventing the "NaN" loss errors common in LLM fine-tuning.

**2. Learning & Optimization Logic**

These "knobs" control how the model learns from your specific dataset.

- **Learning rate**
  - **Input:** Float (e.g., 2e-4, 5e-5).
  - **Function:** Controls the size of the steps the optimizer takes when updating weights.
  - **Result:** High values (e.g., 1e-3) lead to fast but unstable learning and "catastrophic forgetting." Low values (e.g., 1e-6) are safer but may fail to adapt the model to your specific style or data.
- **Learning-rate scheduler type**
  - **Input:** String ("linear", "cosine", "constant", "cosine_with_restarts").
  - **Function:** Defines how the learning rate changes over the course of training.
  - **Result:** "cosine" is standard for smooth convergence; "linear" is often used for shorter instruction-tuning runs.
- **Warmup ratio or warmup steps**
  - **Input:** Float (0.03) or Integer (100).
  - **Function:** Gradually increases the learning rate from zero to the target rate at the start of training.
  - **Result:** Prevents the model from being "shocked" by massive gradients in the first few batches, leading to much more stable convergence.
- **Weight decay**
  - **Input:** Float (e.g., 0.01, 0.1).
  - **Function:** A penalty added to the loss function based on the size of the weights (Regularization).
  - **Result:** Prevents the model from becoming too reliant on specific training examples (overfitting).
- **Optimizer**
  - **Input:** String ("adamw_torch", "paged_adamw_32bit", "paged_adamw_8bit").
  - **Function:** The algorithm used to update weights.
  - **Result:** Using "paged_adamw_8bit" is the standard for QLoRA. It offloads optimizer states to CPU RAM when the GPU is full, effectively preventing OOM errors.

**3. Training Duration & Checkpointing**

These parameters manage the timeline of your fine-tuning run.

- **Number of training epochs**
  - **Input:** Float or Integer (e.g., 1, 3).
  - **Function:** The number of times the model sees the entire dataset.
  - **Result:** For LLM fine-tuning, 1 to 3 epochs is usually sufficient. More can lead to "overfitting," where the model mimics the data exactly but loses its general intelligence.
- **Maximum steps**
  - **Input:** Integer (e.g., 500, 1000).
  - **Function:** Overrides epochs to stop training after a specific number of updates.
  - **Result:** Useful for long datasets where you only want to perform a specific amount of training.
- **Save steps / save strategy**
  - **Input:** Integer (100) / String ("steps", "epoch").
  - **Function:** How often the model "saves" its progress to disk.
  - **Result:** Frequent saving protects against hardware crashes but consumes significant disk space (a 7B model checkpoint is approximately 14GB–28GB).

**4. Logging & Evaluation**

Parameters for tracking the "health" of the training process.

- **Logging steps**
  - **Input:** Integer (e.g., 1, 10).
  - **Function:** How often the loss (error rate) is printed to the console.
  - **Result:** Lower values provide a smoother "Loss Curve" in tools like Weights & Biases (W&B).
- **Evaluation strategy**
  - **Input:** String ("steps", "epoch", "no").
  - **Function:** Determines when to run the model against a "validation set" it hasn't seen yet.
  - **Result:** Essential for verifying that the model is actually learning and not just memorizing.
- **Report destination**
  - **Input:** String or List ("tensorboard", "wandb", "none").
  - **Function:** Where to send the training metrics for visualization.

**5. Advanced Optimization & Stability**

These parameters ensure the training process doesn't "explode" and that the model updates its weights in a controlled manner.

- **Maximum gradient norm**
  - **Input:** Float (e.g., 0.3, 0.5, 1.0).
  - **Function:** Clips the maximum value of the gradients (the steepness of the update).
  - **Result:** This is vital for model stability, especially in Mixture-of-Experts (MoE) or 4-bit models. It prevents a single "bad" batch from causing massive weight shifts that would ruin the pre-trained knowledge.
- **Warmup steps**
  - **Input:** Integer (e.g., 100, 500).
  - **Function:** The number of initial steps where the learning rate grows from zero to its maximum value.
  - **Result:** Unlike warmup ratio (which is a percentage of total training), this provides a fixed window of time for the model to "warm up" its adapters. It leads to much more stable loss curves at the very beginning of a run.
- **DDP find unused parameters**
  - **Input:** Boolean (True, False).
  - **Function:** Used in multi-GPU (Distributed Data Parallel) training to check for layers that aren't participating in the gradient calculation.
  - **Result:** Setting this to False reduces overhead and speeds up training. It is almost always set to False when using LoRA because the adapters are the only things being updated.

**6. Model Selection & Checkpoint Management**

These parameters control which version of the model you actually keep and how much disk space you use.

- **Load best model at end**
  - **Input:** Boolean (True, False).
  - **Function:** At the end of the training, the trainer will automatically reload the weights from the version that performed best on your evaluation set.
  - **Result:** Ensures that even if the model started "overfitting" in the final epoch, you walk away with the most generalized version of your fine-tune.
- **Metric for best model**
  - **Input:** String (e.g., "eval_loss", "accuracy").
  - **Function:** Specifies the criteria used to decide which model version is the "best."
  - **Result:** Usually set to `eval_loss`. It directs the trainer to prioritize the model that had the lowest error on data it wasn't trained on.
- **Greater is better flag**
  - **Input:** Boolean (True, False).
  - **Function:** Tells the trainer whether a higher value for your chosen metric is good (like Accuracy) or bad (like Loss).
  - **Result:** For `eval_loss`, this must be False. This setting prevents logic errors where the trainer accidentally saves the worst-performing model.
- **Save total limit**
  - **Input:** Integer (e.g., 2).
  - **Function:** Limits the number of model checkpoints saved in your output directory.
  - **Result:** Crucial for disk management. Since each LLM checkpoint can be several gigabytes, this prevents your hard drive or cloud storage from filling up by deleting older, inferior checkpoints.

**7. Data Handling & Performance**

- **Remove unused columns**
  - **Input:** Boolean (True, False).
  - **Function:** Automatically drops columns from your dataset that aren't mentioned in the model's forward function.
  - **Result:** Setting this to False is often necessary when using custom datasets or the TRL supervised fine-tuning trainer to ensure the "text" or "label" columns aren't accidentally deleted before the trainer can process them.
- **Dataloader pin memory**
  - **Input:** Boolean (True, False).
  - **Function:** Keeps the data in "pinned" (non-pageable) CPU memory to speed up transfers to the GPU.
  - **Result:** While it can speed up data loading, setting it to False is a safer bet on systems with limited RAM to avoid system-wide lag or crashes.
- **Group by length**
  - **Input:** Boolean (True, False).
  - **Function:** Batches together sequences of similar lengths.
  - **Result:** If False, the trainer uses random sampling. While True can speed up training by reducing padding, it is often disabled for models with specific architectures like MoE (Phi-3.5 or Ministral) to maintain uniform distribution across the "experts."

**8. Logging & Identification**

- **Run name**
  - **Input:** String (e.g., `"phi-3.5-moe-lora-qa"`).
  - **Function:** A human-readable label for this specific training experiment.
  - **Result:** Used to identify the run in logging dashboards like Weights & Biases or Tensorboard. This makes it much easier to compare different hyperparameter settings later.
- **Output directory**
  - **Input:** String/Path.
  - **Function:** The folder where all logs, checkpoints, and the final model will be saved.
  - **Result:** Organizing these by run names prevents you from accidentally overwriting a successful fine-tune with a new experiment.

**Special SFTTrainer Parameters (TRL Specific)**

Beyond the standard training arguments, the TRL supervised fine-tuning trainer uses these inputs:

- **Packing (Boolean):** Combines multiple short examples into a single sequence.
  - **Result:** Increases training speed by 2x–4x by eliminating wasted space (padding) in your GPU memory.
- **Maximum sequence length (Integer):** The maximum context window for training (e.g., 2048, 4096).
  - **Result:** Directly impacts VRAM. Doubling this usually requires significantly more memory.

---

## 3. System Overview

The repository is a reproducible research workbench that studies, fine-tunes, and evaluates modern LLMs across five architectural families: dense decoders, Mixture-of-Experts, hybrid SSM–Transformer models, large reasoning models, and small language models. Every experiment is driven by a YAML configuration, orchestrated through a single modular Python package, and evaluated with both intrinsic (perplexity) and extrinsic (ROUGE, BLEU, generation-strategy comparison) metrics.

The workbench is designed to be the **architecture companion** to the *A Survey of LLM Fine-Tuning Optimization* project. Where that repository explains how to train models efficiently, this one explains what modern LLMs are and how their architectural differences manifest under a shared fine-tuning and evaluation pipeline. The codebase is intentionally small so each architectural idea can be read end-to-end, and the system boundary covers the data pipeline, tokenization, model loading, quantization, PEFT configuration, training orchestration, resource monitoring, and the shared evaluation suite.

---

## 4. Methodology

### System Context

#### Objective

Study, fine-tune, and evaluate modern LLM architectural families — dense decoders, Mixture-of-Experts, hybrid SSM–Transformer, large reasoning models, and small language models — under a fixed data pipeline and a fixed evaluation protocol, and make the entire survey reproducible through YAML-driven orchestration, chat-template awareness, and a shared evaluation suite.

#### System Boundary

The survey covers the base models and their chat templates, the Kaggle StackSample dataset and its cleaning and framing pipeline, the model loader and quantization configuration, the PEFT/LoRA configuration, the training-arguments builder and trainer orchestration, per-epoch resource monitoring, the intrinsic and extrinsic evaluation metrics, the five generation-strategy comparison, and the unified comparison tables. It does **not** propose a new architecture, and it does not compare against external baselines outside the surveyed models.

### 4.1 Survey Methodology

The repository is structured around a single principle: **every surveyed architecture is exposed as a runnable experiment driven entirely by a YAML file**, and every experiment is evaluated on a common footing. This is the standard methodology of controlled empirical comparison, applied to the LLM architecture design space.

Each model in the survey is loaded through the same `transformers` + `peft` stack, tokenized with its own chat template, and trained through the same training-arguments builder. This design has three consequences:

1. **No model-specific implementation drift.** Because every model delegates to the same upstream loader and trainer, differences in observed behaviour are attributable to the architectures themselves, not to divergent re-implementations.
2. **YAML is the single source of truth.** Every hyperparameter — model name, quantization config, LoRA rank, batch size, learning rate, attention implementation — lives in a version-controlled YAML file that is deep-merged with the base configuration file. No magic numbers exist in code.
3. **Artifacts are uniform across models.** Every run writes to a dedicated output directory, and the evaluation notebook discovers them automatically.

### 4.2 Fixed Backbone and Fixed Data Pipeline

To make the comparison meaningful, the survey fixes the following across all experiments:

- **Base models:** `EleutherAI/pythia-410m`, `gpt2-medium`, `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen3-8B`, `microsoft/Phi-3.5-MoE-instruct`, and `microsoft/Phi-3.5-mini-instruct`. Additional models are implemented but not trained in the default pipeline due to compute constraints (DeepSeek-V2-Lite, Jamba2-3B, Qwen1.5-MoE, Qwen3-4B-Thinking, DeepSeek-R1-Distill-Qwen-1.5B, LFM2.5-1.2B-Thinking, Phi-4-mini-reasoning, Ministral-3-3B-Reasoning, Gemma-3-1B, SmolLM3-3B).
- **Dataset:** Kaggle StackSample (StackOverflow Q&A). The dataset is real, noisy, license-friendly, and supports every downstream task format. The top 100 highest-scoring questions are kept per run to keep training tractable.
- **Data pipeline:** Polars lazy CSV parsing, HTML stripping, quality filtering (score > 5), inner join of questions and answers, and a task-specific framing step. Splits are 80/14/6 train/test/val by unique question title.
- **Tokenizer:** model-specific chat templates applied through the dataset dictionary builder.
- **Evaluation protocol:** held-out test set, deterministic generation, perplexity as the intrinsic metric, and ROUGE / BLEU as the extrinsic metrics.

Because the dataset, data pipeline, and evaluation protocol are identical across models, the observed differences are attributable to the architectures themselves rather than to confounds in the pipeline.

### 4.3 Cross-Family Benchmark Protocol

The comparison protocol proceeds in two stages, mirroring the two families of metrics documented in Sections 4.6 through 4.9:

1. **Training-time diagnostics.** Each run logs a per-epoch summary with wall-clock time, average CPU, and average memory. These metrics are **not comparable across models** — their purpose is to verify that a specific run converged cleanly and that the training dynamics are consistent with the architecture's theoretical behaviour.
2. **Post-hoc evaluation.** Once every run has completed, the evaluation comparison notebook loads each saved model, computes perplexity on the test split, evaluates ROUGE and BLEU against the human references, and sweeps five generation strategies (greedy, beam search, top-k, top-p, temperature sampling) with their respective ROUGE / BLEU / time profiles.

The output is a unified comparison table that makes cross-family comparison mechanical and reveals which generation strategy is best for which architecture.

### 4.4 Model Family Taxonomy

All models in this taxonomy stem from the Transformer Language Model (Transformer LM) architecture, divided into five distinct structural and training paradigms:

**Dense Decoder**
- Architecture: Every parameter is active for every token, offering predictable scaling and the highest knowledge density.
- Models: Pythia-410M, GPT-2-medium, Llama-3.1-8B, Qwen3-8B, Falcon-3-7B, OLMo-2-7B, Phi-3.5-mini.

**Sparse / Mixture-of-Experts (MoE)**
- Architecture: A router selects the top-k experts per token. Total parameter count can be 10–50× the active parameter count, delivering massive capacity at the compute cost of a small model.
- Models: Phi-3.5-MoE (16 experts), Phi-mini-MoE, Qwen1.5-MoE (64 experts), DeepSeek-V2-Lite (MLA + MoE).

**Hybrid (State-Space Model + Attention)**
- Architecture: Interleaves Mamba (linear state-space) layers with sparse attention layers, enabling linear-time inference for 100k+ token contexts while retaining global recall.
- Models: Jamba 2 (Mamba + Attention), Falcon-Mamba (reference).

**Reasoning-Tuned / Large Reasoning Model (LRM)**
- Architecture: Trained with chain-of-thought reinforcement learning (RL) to leverage inference-time compute scaling—allowing a small model thinking for 20 seconds to often outperform a larger dense model answering in one second.
- Models: Qwen3-4B-Thinking, DeepSeek-R1-Distill-Qwen-1.5B, Phi-4-mini-reasoning, Ministral-3-3B-Reasoning, LFM2.5-1.2B-Thinking.

**Small Language Model (SLM)**
- Architecture: Compact models (100M–10B parameters) trained on heavily curated, "textbook-quality" data so they can run locally on phones and laptops.
- Models: Phi-3.5-mini, Gemma-3-1B, Ministral-3-3B, SmolLM3-3B.

### 4.5 Models Surveyed

| Category | Model | Params | Active | Technique | Config |
|---|---|---|---|---|---|
| GPT (small) | `EleutherAI/pythia-410m` | 405M | 405M | Full FT | `pythia_410m.yaml` |
| GPT (small) | `gpt2-medium` | 355M | 355M | Full FT | `gpt2_medium.yaml` |
| GPT (large) | `meta-llama/Llama-3.1-8B-Instruct` | 8B | 8B | QLoRA | `llama_3_1_8b.yaml` |
| Qwen | `Qwen/Qwen3-8B` | 8B | 8B | QLoRA | `qwen3_8b.yaml` |
| MoE | `microsoft/Phi-3.5-MoE-instruct` | 42B | 6.6B | BF16 LoRA | `phi_3_5_moe.yaml` |
| SLM | `microsoft/Phi-3.5-mini-instruct` | 3.8B | 3.8B | QLoRA | `phi_3_5_mini.yaml` |

Additional models implemented but not trained in the default pipeline (due to compute constraints): DeepSeek-V2-Lite, Jamba2-3B, Qwen1.5-MoE, Qwen3-4B-Thinking, DeepSeek-R1-Distill-Qwen-1.5B, LFM2.5-1.2B-Thinking, Phi-4-mini-reasoning, Ministral-3-3B-Reasoning, Gemma-3-1B, SmolLM3-3B.

### 4.6 Evaluation Metrics

Evaluation in this repository happens at two distinct stages of the pipeline, and each stage tracks a different family of metrics.

**Stage 1 — Training-time diagnostics (per model).** Each run produces a per-epoch table with wall-clock time, average CPU, and average memory. These metrics are model-specific and are **not comparable across models**.

**Stage 2 — Post-hoc evaluation (shared).** Once training completes, the evaluation notebook loads every saved model and evaluates it on the same test split using a shared metric family:

| Metric | Definition |
|---|---|
| **Perplexity** | Intrinsic language-modelling quality on the test split |
| **ROUGE-1 / ROUGE-2 / ROUGE-L** | N-gram and longest-common-subsequence overlap against human references |
| **BLEU** | Precision-focused n-gram overlap with brevity penalty |
| **Generation-strategy profile** | ROUGE / BLEU / time for greedy, beam search (4), top-k (50), top-p (0.9), temperature (0.8) |
| **Resource usage** | Average seconds per query, CPU%, memory% |

These metrics are **comparable across models** because the generation prompt, the decoding configuration, and the reference set are identical.

### 4.7 Fine-Tuning Results

Fine-tuning results (StackSample Q&A, 3 epochs, RTX A4000/A100):

| Model | Technique | Epoch time | Final train loss | Val loss trajectory |
|---|---|---|---|---|
| Pythia-410M | Full FT | 18.4 s | 1.77 | 2.60 -> 3.20 -> 3.08 |
| GPT-2-medium | Full FT | 35.9 s | 2.08 | 2.79 -> 2.88 -> 2.92 |
| Llama-3.1-8B | QLoRA (r=64) | 197.9 s | 1.68 | 2.06 -> 2.02 -> 2.05 |
| Qwen3-8B | QLoRA (r=64) | 197.6 s | 1.73 | 2.15 -> 2.15 -> 2.25 |
| Phi-3.5-MoE | BF16 LoRA (r=16, q/v) | — | — | (requires ≥ 80 GB) |
| Phi-3.5-mini | QLoRA (r=16) | 213.9 s | 9.17 | 9.58 -> 8.88 -> 8.76 |

### 4.8 Evaluation Results

Evaluation results (greedy decoding unless noted):

| Model | Perplexity | ROUGE-1 | ROUGE-L | BLEU |
|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B | 11.72 | 0.227 | 0.141 | 0.019 |
| Qwen3-4B-Thinking | 5.40 | 0.223 | 0.154 | 0.015 |

### 4.9 Generation-Strategy Comparison

Generation-strategy comparison (DeepSeek-R1-Distill-Qwen-1.5B):

| Strategy | ROUGE-1 | ROUGE-L | BLEU | Avg (s) |
|---|---|---|---|---|
| Greedy | 0.286 | 0.168 | 0.035 | 4.37 |
| Beam search (4) | 0.273 | 0.168 | 0.013 | 4.37 |
| Top-k (50) | 0.207 | 0.125 | 0.009 | 4.24 |
| Top-p (0.9) | 0.223 | 0.140 | 0.007 | 4.25 |
| Temperature (0.8) | 0.198 | 0.129 | 0.006 | 4.19 |

**Interpretation:** For factual Q&A, greedy decoding is the single best strategy across every overlap metric. Sampling methods add diversity at the cost of relevance — exactly the opposite of what you'd want for storytelling tasks.

---

## 5. Repository Structure, Installation, Usage, Configuration, and Reproducibility

### 5.1 Repository Structure

The source file does not include the full repository-structure section in its visible content; the table of contents indicates that the repository is organised as a modular Python package with a data pipeline, model loaders and quantization, PEFT configuration, training orchestration and callbacks, evaluation metrics and generation strategies, and YAML configuration files that deep-merge with a base configuration.

### 5.2 Prerequisites

The repository is designed for Python 3.10 or newer, PyTorch 2.10 or newer, Transformers 4.57, and PEFT 0.6 or newer, with access to Hugging Face model weights (some gated models require a Hugging Face token) and the Kaggle StackSample dataset.

### 5.3 Kaggle API Credentials

The StackSample dataset is hosted on Kaggle and requires an API token. Create a Kaggle account if you do not have one, generate an API token from the account settings, place the `kaggle.json` file in the standard location with restricted permissions, and verify access by listing datasets matching "stacksample". Alternatively, export your Kaggle username and key as environment variables.

### 5.4 Environment Installation

Clone the repository, create an isolated Python virtual environment, install the pinned dependencies, install the package in editable mode, and authenticate with Hugging Face if you plan to use gated models such as the Meta Llama checkpoints.

### 5.5 Data Preparation

Download the StackSample dataset via the Kaggle CLI into the data directory, unzipping the archive. The dataset contains `Questions.csv`, `Answers.csv`, and `Tags.csv`, together exceeding 3.5 GB. The loader uses Polars lazy CSV parsing and filters down to the top-N highest-scoring questions before any HTML cleaning, keeping peak RAM usage typically under 4 GB. The cleaning pipeline strips HTML, applies quality filtering with a score threshold greater than 5, performs an inner join between answers and questions, frames each task-specific example, and splits the dataset 80/14/6 by unique question title.

### 5.6 Running Experiments

Each surveyed architecture is run through its YAML configuration file. Training produces per-epoch diagnostics with wall-clock time, average CPU, and average memory. After training, the evaluation comparison notebook loads every saved model, computes perplexity on the test split, evaluates ROUGE and BLEU against human references, and sweeps the five generation strategies with their ROUGE, BLEU, and time profiles. The evaluation results and generation-strategy comparisons are presented in Sections 4.8 and 4.9.

### 5.7 Configuration Reference

Every experiment is driven by a YAML configuration file that deep-merges with the base configuration. Hyperparameters covered include the model name and chat template, quantization configuration, LoRA configuration, training arguments, and attention implementation. The Hugging Face API parameter reference in Section 2.6 documents the tokenizer, model-loading, and training-argument parameters in detail.

### 5.8 Reproducibility

The framework is described as a reproducible empirical survey. Reproducibility is enforced through YAML-driven orchestration with deep-merged configuration inheritance, a shared data pipeline, chat-template-aware tokenization, a shared evaluation suite, and uniform output directories per model. Every experiment can be re-run from a version-controlled YAML file, and downstream evaluation is mechanical because all saved models follow the same output layout and are evaluated on the same test split with identical generation settings.

---

## 6. Conclusion

This repository provides a reproducible research workbench and empirical survey of modern Large Language Model architectures across five families: dense decoders, Mixture-of-Experts, hybrid SSM–Transformer models, large reasoning models, and small language models. By fixing the data pipeline, chat-template-aware tokenization, and evaluation protocol, and by driving every experiment from a YAML configuration file, the survey makes the architectural design space legible and comparable.

The workbench is designed as the architecture companion to the fine-tuning optimization survey: together, the two repositories form a coherent reference for the architecture and training sides of modern LLM engineering. The documentation of modern components — tokenizers, attention variants, positional encodings, normalization and activation functions — with the trade-offs of each, provides the conceptual foundation for interpreting the empirical results. The intrinsic and extrinsic evaluation metrics, together with the five-strategy generation comparison, provide a reusable evaluation protocol for future architectural studies.

---

## 7. Ethics and Intended Use

This repository is intended strictly for academic and educational research on LLM architectures and fine-tuning pipelines. The surveyed models and datasets retain their original licenses and terms of use, and users are responsible for compliance with the respective model cards and dataset licenses before redistribution. Benchmark results should be interpreted under the fixed evaluation protocol rather than as a universal leaderboard, since training-time diagnostics are model-specific and only post-hoc evaluation metrics under identical generation settings are comparable across models. If you fork this repository, preserve the attribution and licensing sections that accompany the dataset and base models.

---

## 8. References

If you use this repository in academic work, please cite the underlying architectures, fine-tuning methods, and evaluation resources. The foundations section draws on the published literature for dense Transformers, Mixture-of-Experts, state-space and hybrid models, positional encodings such as RoPE and ALiBi, normalization and activation functions such as RMSNorm and SwiGLU, fine-tuning methods including LoRA, QLoRA, RLHF and DPO, and generation strategies. Model cards for the surveyed checkpoints — including the Pythia, GPT-2, Llama 3.1, Qwen 3, Phi-3.5 MoE and Phi-3.5 mini families, together with the additional implemented models — are available on Hugging Face, and the StackSample dataset is distributed by Stack Overflow on Kaggle under CC-BY-SA 3.0.

---

## 9. License

MIT License. See `LICENSE` for the full text.

**Acknowledgements and licensing notes.**

- **Code:** MIT License.
- **Dataset:** The StackSample dataset is licensed by Stack Overflow under **CC-BY-SA 3.0**. Respect its attribution requirements.
- **Base models:** Individual model weights retain their original licenses (Llama 3.1 Community License, Qwen License, Phi-3.5 License, Apache 2.0, etc.) — check each model card before redistribution.

Provided for academic and educational research use. If you fork this repository, preserve the attribution and licensing sections that accompany the dataset and base models.

---

## About

This repository is maintained as a reproducible academic research artefact and a systems-level reference for the LLM architecture design space. It is intended to support comparative empirical studies of LLM architectural families on a common footing, educational use as a working codebase that operationalises the components and fine-tuning pipelines documented in the Foundations section, extension with new architectures and evaluation metrics through the YAML configuration system, and reproducibility audits of the surveyed models using the shared data pipeline and evaluation suite.

It is the architecture companion to the *A Survey of LLM Fine-Tuning Optimization* project — where that repository explains how to train modern LLMs efficiently, this one explains what modern LLMs are and how their architectural differences manifest under a shared pipeline. Together, the two projects form a coherent reference for the architecture and training sides of modern LLM engineering.
