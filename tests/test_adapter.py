"""Unit test suite for VOIX Style Projection Adapter (Phase 4)."""

import pytest
import torch
import torch.nn as nn

from voix.models.adapter import StyleAdapter


class TestStyleAdapter:
    """Test StyleAdapter shapes, gradient flow, and normalization."""

    def test_parameter_count_and_shapes(self):
        adapter = StyleAdapter(in_dim=192, hidden_dim=256, out_dim=256)
        total_params = sum(p.numel() for p in adapter.parameters())
        trainable = sum(p.numel() for p in adapter.parameters() if p.requires_grad)

        assert total_params == trainable
        assert 100_000 < total_params < 200_000, f"Expected ~148k parameters, got {total_params}"

    def test_forward_batch_2d(self):
        adapter = StyleAdapter(in_dim=192, hidden_dim=256, out_dim=256)
        B = 16
        e_s = torch.randn(B, 192)
        s_hat = adapter(e_s)

        assert s_hat.shape == (B, 256)
        assert torch.isfinite(s_hat).all()

    def test_forward_single_vector_1d(self):
        adapter = StyleAdapter(in_dim=192, hidden_dim=256, out_dim=256)
        e_s = torch.randn(192)
        s_hat = adapter(e_s)

        assert s_hat.shape == (256,)
        assert torch.isfinite(s_hat).all()

    def test_gradient_flow(self):
        adapter = StyleAdapter(in_dim=192, hidden_dim=256, out_dim=256)
        B = 8
        e_s = torch.randn(B, 192, requires_grad=True)
        target = torch.randn(B, 256)

        s_hat = adapter(e_s)
        loss = nn.functional.mse_loss(s_hat, target)
        loss.backward()

        for name, p in adapter.named_parameters():
            assert p.grad is not None, f"No gradient for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"

        assert e_s.grad is not None

    def test_output_normalization(self):
        adapter = StyleAdapter(in_dim=192, hidden_dim=256, out_dim=256, normalize_output=True)
        B = 4
        e_s = torch.randn(B, 192)
        s_hat = adapter(e_s)

        norm_timbre = torch.norm(s_hat[:, :128], p=2, dim=-1)
        norm_prosody = torch.norm(s_hat[:, 128:], p=2, dim=-1)
        assert torch.allclose(norm_timbre, torch.ones(B), atol=1e-5)
        assert torch.allclose(norm_prosody, torch.ones(B), atol=1e-5)

    def test_numerical_stability(self):
        adapter = StyleAdapter(in_dim=192, hidden_dim=256, out_dim=256)
        extreme = torch.cat([
            torch.zeros(4, 192),
            torch.ones(4, 192) * 50.0,
            torch.randn(4, 192) * 10.0,
        ], dim=0)

        out = adapter(extreme)
        assert torch.isfinite(out).all()

    def test_whiten_input_is_fixed_and_differentiable(self):
        adapter = StyleAdapter(in_dim=192, hidden_dim=256, out_dim=256, whiten_input=True)
        mean = torch.randn(192)
        whiten = torch.eye(192) * 0.5
        adapter.set_input_whitening(mean, whiten)

        e_s = torch.randn(8, 192, requires_grad=True)
        out = adapter(e_s)
        assert out.shape == (8, 256)
        assert torch.isfinite(out).all()

        out.sum().backward()
        assert e_s.grad is not None
        assert torch.isfinite(e_s.grad).all()
        # Buffers are fixed: whitening is not a learned parameter.
        assert sum(p.numel() for p in adapter.parameters()) == sum(
            p.numel() for p in StyleAdapter(192, 256, 256).parameters()
        )

    def test_whiten_input_rejects_wrong_shape(self):
        adapter = StyleAdapter(in_dim=192, hidden_dim=256, out_dim=256, whiten_input=True)
        with pytest.raises(ValueError):
            adapter.set_input_whitening(torch.zeros(191), torch.eye(192))
