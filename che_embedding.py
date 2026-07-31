"""
Continuous Harmonic Embedding (CHE)
------------------------------------
A continuous-signal tokenization alternative to discrete lookup tables.
Decomposes continuous inputs into multi-frequency harmonic Fourier series:
    CHE(x) = [sin(1 * w0 * x), cos(1 * w0 * x), ..., sin(K * w0 * x), cos(K * w0 * x)]

Author: GitHub User
License: MIT
"""

import math
import torch
import torch.nn as nn


class ContinuousHarmonicEmbedding(nn.Module):
    """
    Continuous Harmonic Embedding (CHE) Layer
    
    Transforms scalar or continuous multi-dimensional input values into high-dimensional
    harmonic representations using learned or fixed Fourier frequency bases.
    """
    def __init__(self, num_harmonics: int, in_features: int = 1, base_freq: float = 1.0, trainable_freqs: bool = True):
        super().__init__()
        self.num_harmonics = num_harmonics
        self.in_features = in_features
        
        # Fundamental harmonic frequencies multiplier (1x, 2x, 3x, ..., Kx)
        frequencies = torch.linspace(1, num_harmonics, steps=num_harmonics) * base_freq
        
        if trainable_freqs:
            # Frequencies can adaptively fine-tune during backpropagation
            self.frequencies = nn.Parameter(frequencies.repeat(in_features, 1))
        else:
            self.register_buffer("frequencies", frequencies.repeat(in_features, 1))

    @property
    def output_dim(self) -> int:
        """Calculates total output dimension: in_features * num_harmonics * 2 (sin + cos)."""
        return self.in_features * self.num_harmonics * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass converting continuous values into harmonic wave features.
        
        Args:
            x (torch.Tensor): Continuous input tensor of shape (..., in_features)
            
        Returns:
            torch.Tensor: Continuous Harmonic Embeddings of shape (..., output_dim)
        """
        # Ensure input shape matching
        if x.shape[-1] != self.in_features:
            x = x.unsqueeze(-1)
            
        # Shape expansion for matrix multiplication with frequencies
        # x_expanded: (..., in_features, 1)
        x_expanded = x.unsqueeze(-1)
        
        # Phase angles theta_k = k * omega_0 * x
        # angles shape: (..., in_features, num_harmonics)
        angles = x_expanded * self.frequencies
        
        # Harmonic decomposition into Sine and Cosine bases
        sin_waves = torch.sin(angles)
        cos_waves = torch.cos(angles)
        
        # Concatenate sin and cos along the last dimension
        # harmonic_waves shape: (..., in_features, num_harmonics * 2)
        harmonic_waves = torch.cat([sin_waves, cos_waves], dim=-1)
        
        # Flatten feature dimensions to generate single vector representation
        output_shape = list(x.shape[:-1]) + [self.output_dim]
        return harmonic_waves.view(*output_shape)


if __name__ == "__main__":
    # Unit Test / Proof-of-Concept verification
    batch_size = 4
    seq_len = 32
    continuous_signal_dim = 1  # E.g., continuous audio wave, sensor values, or smooth time indices
    harmonics = 16

    che_layer = ContinuousHarmonicEmbedding(
        num_harmonics=harmonics, 
        in_features=continuous_signal_dim,
        trainable_freqs=True
    )
    
    # Continuous random input values (float values instead of discrete token IDs)
    continuous_input = torch.randn(batch_size, seq_len, continuous_signal_dim)
    
    embedded_output = che_layer(continuous_input)
    
    print("--- CHE Layer Execution Successful ---")
    print(f"Input Shape       : {continuous_input.shape}")
    print(f"Output Shape      : {embedded_output.shape}")
    print(f"Embedding Dimension: {che_layer.output_dim} (Harmonic Sin/Cos Features)")
