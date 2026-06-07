# Java LLM Framework

Java LLM Framework is a production-grade Large Language Model system written in Java 21+ designed for training, fine-tuning, inference, and research experimentation of transformer-based models in a fully Java-native environment. It is built as a modular deep learning stack similar in concept to PyTorch + Hugging Face Transformers but optimized for Java performance and JVM-based deployment.

## Overview
This framework provides a full pipeline for LLM development including tensor computation, tokenization, transformer architecture, training, inference, dataset processing, API services, and observability. It supports GPT-style models, encoder-decoder transformers, and mixture-of-experts architectures with scalable and extensible design.

## Core Features
Includes multi-head self-attention, rotary positional embeddings, RMSNorm and LayerNorm, SwiGLU and GELU activations, KV caching, quantized inference, and multiple sampling strategies such as greedy decoding, beam search, top-k, and top-p sampling. It supports FP32, FP16, BF16, INT8, and INT4 precision modes along with mixed precision training and gradient checkpointing.

## Tensor Engine
Provides N-dimensional tensor operations, broadcasting, SIMD acceleration via JVM Vector API, memory pooling, off-heap storage, and automatic differentiation with computation graph tracking for backpropagation. It is designed to minimize garbage collection overhead and maximize CPU/GPU efficiency.

## Tokenization System
Implements BPE, SentencePiece, and WordPiece tokenizers with streaming support, UTF-8 optimization, vocabulary serialization, and compatibility with Hugging Face tokenizers for interoperability with existing models.

## Transformer Engine
Implements embeddings, positional encoding (learned, RoPE, ALiBi), multi-head attention, feed-forward networks, normalization layers, and residual connections. Supports decoder-only GPT models, encoder-decoder models, and mixture-of-experts architectures.

## Training Engine
Supports full pretraining, LoRA and QLoRA fine-tuning, AdamW, Lion, and Adafactor optimizers, gradient accumulation, distributed training (data and tensor parallelism), cosine and linear learning rate scheduling, and mixed precision training for performance optimization.

## Inference Engine
Handles text generation with KV caching, streaming outputs, quantized inference, batching, and multiple decoding strategies including greedy, beam search, top-k, top-p, temperature sampling, and repetition penalties.

## Dataset Pipeline
Supports JSONL, TXT, Parquet, and Arrow formats with streaming, sharding, memory mapping, token packing, and large-scale dataset handling for efficient training pipelines.

## API Layer
Built using Spring Boot and provides REST endpoints for chat, text generation, embeddings, and tokenization. Also includes WebSocket streaming and CLI tools for local model interaction.

## Observability
Uses OpenTelemetry and Micrometer for metrics, profiling, memory tracking, throughput monitoring, and performance debugging of training and inference workloads.

## Project Structure
java-llm-framework/ includes modules: llm-core, llm-tensor, llm-tokenizer, llm-transformer, llm-training, llm-inference, llm-dataset, llm-api, llm-cli, llm-observability, llm-benchmarks, llm-tests managed via Maven multi-module build system.

## Requirements
Java 21+, Maven 3.9+, optional CUDA toolkit for GPU acceleration, recommended 16 GB RAM minimum, and SSD storage for dataset handling.

## Installation
Clone repository, run mvn clean install to build all modules, and execute mvn test for validation.

## Running
Start REST API using mvn spring-boot:run or run CLI chatbot using java -jar llm-cli.jar.

## API Usage
Supports endpoints for /chat, /generate, /embeddings, and /tokenize with JSON-based request format including prompt, maxTokens, and temperature parameters.

## Training
Supports dataset-based training using JSONL files, configurable epochs and batch sizes, and fine-tuning via LoRA checkpoint loading.

## Roadmap
Future improvements include Flash Attention, Vulkan compute backend, multi-node distributed training, improved quantization pipelines, and RLHF integration.

## License
MIT License
