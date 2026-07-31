# continuous-harmonic-embedding
A continuous-signal embedding paradigm replacing discrete token lookup tables with multi-frequency Fourier harmonic decomposition for smooth, infinite-resolution representations.
# Continuous Harmonic Embedding (CHE)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Framework: PyTorch](https://img.shields.io/badge/Framework-PyTorch-ee4c2c.svg)](https://pytorch.org/)

A foundational embedding paradigm replacing discrete token lookup tables with continuous multi-frequency Fourier signal decomposition.

---

## 💡 Concept & Motivation

Traditional Large Language Models (LLMs) rely on **Discrete Tokenization**, which converts continuous reality into quantized integer IDs (e.g., WordPiece, Byte-Pair Encoding). This creates severe limitations:
1. **Out-of-Vocabulary (OOV) Bottleneck:** Arbitrary continuous data (signals, physics measurements, high-resolution audio) cannot be cleanly mapped.
2. **Loss of Topographic Smoothness:** Integer IDs ($101, 102$) carry no inherent physical proximity or continuity.

**CHE (Continuous Harmonic Embedding)** shifts tokenization to continuous harmonic space. Inputs ($x \in \mathbb{R}$) are projected directly into a series of orthogonal sine/cosine basis functions across harmonic frequencies:

$$\text{CHE}(x) = \Big[ \sin(\omega_1 x), \cos(\omega_1 x), \sin(\omega_2 x), \cos(\omega_2 x), \dots, \sin(\omega_K x), \cos(\omega_K x) \Big]$$

This forms a **smooth, infinite-resolution representation** natively compatible with wave-based models like the **Phase-State Space Model (PSSM)**.

---

## ⚡ Key Advantages

- **Zero Quantization Error:** Processes true continuous floating-point inputs without forced discretization.
- **Differentiable Frequency Spectrum:** Frequencies $(\omega_k)$ can be trained end-to-end via gradient descent to automatically discover optimal feature bands.
- **Orthogonal Fourier Base:** Guarantees linear independence between harmonic features, maximizing information density per channel.
- **Natural Analog/Quantum Alignment:** Output phases directly represent state angles ($\theta$) suitable for continuous phase-interference systems.

---

## 🛠️ Usage Example

```python
import torch
from che_embedding import ContinuousHarmonicEmbedding

# Initialize CHE layer with 32 harmonic frequencies for 1D continuous signals
che = ContinuousHarmonicEmbedding(num_harmonics=32, in_features=1)

# Continuous floating-point inputs (e.g., sensor inputs, continuous time, physical states)
signals = torch.tensor([[0.125], [0.500], [0.875]])

# Generate continuous embeddings
embedded = che(signals)

print(f"Input Shape : {signals.shape}")    # torch.Size([3, 1])
print(f"Output Shape: {embedded.shape}")   # torch.Size([3, 64]) -> (32 sin + 32 cos)
