# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

import vllm.model_executor.models.apertus2 as apertus2
from vllm.config import CompilationMode
from vllm.model_executor.models.apertus2 import (
    Apertus2Attention,
    merge_branch_with_residual,
    quantile_balancing_routing,
    quantile_balancing_routing_native,
)


@pytest.mark.parametrize("correction_value", [None, 0.0, 1.0])
def test_checkpoint_loader_accepts_only_zero_legacy_correction(
    monkeypatch, correction_value
) -> None:
    class FakeLoader:
        def __init__(self, module, **kwargs):
            pass

        def load_weights(self, weights, mapper=None):
            return {name for name, tensor in weights}

    monkeypatch.setattr(apertus2, "AutoWeightsLoader", FakeLoader)
    model = apertus2.Apertus2ForCausalLM.__new__(apertus2.Apertus2ForCausalLM)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(tie_word_embeddings=False)
    beta_name = "model.layers.1.mlp.gate.qb_beta"
    weights = [(beta_name, torch.tensor([0.13, -0.7]))]
    if correction_value is not None:
        weights.append(
            (
                "model.layers.1.mlp.gate.e_score_correction_bias",
                torch.full((2,), correction_value),
            )
        )
    if correction_value:
        with pytest.raises(ValueError, match="nonzero legacy correction buffer"):
            model.load_weights(iter(weights))
    else:
        assert model.load_weights(iter(weights)) == {beta_name}


def test_moe_rejects_non_qb_checkpoint() -> None:
    with pytest.raises(ValueError, match="only QB routing"):
        apertus2.Apertus2MoE(SimpleNamespace(use_quantile_balancing=False))


def _qb_reference(
    logits: torch.Tensor,
    qb_beta: torch.Tensor,
    top_k: int,
    renormalize: bool,
    sigmoid_selection: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = logits.float()
    qb_scores = torch.sigmoid(logits) if sigmoid_selection else logits
    ids = torch.topk(qb_scores - qb_beta.float(), top_k, dim=-1, sorted=False).indices
    weights = torch.sigmoid(logits).gather(1, ids)
    if renormalize:
        weights /= weights.sum(dim=-1, keepdim=True) + 1e-20
    return weights.float(), ids.int()


@pytest.mark.parametrize("sigmoid_selection", [True, False])
@pytest.mark.parametrize("renormalize", [False, True])
def test_quantile_balancing_routing_matches_reference(
    renormalize: bool, sigmoid_selection: bool
) -> None:
    logits = torch.tensor(
        [
            [3.0, -1.0, 0.5, 2.0, -4.0],
            [-2.0, 5.0, 0.0, 1.0, 4.0],
        ],
        dtype=torch.bfloat16,
    )
    qb_beta = torch.tensor([0.5, -0.25, 1.0, 0.0, -2.0])
    logits_before = logits.clone()
    beta_before = qb_beta.clone()

    actual = quantile_balancing_routing_native(
        logits,
        qb_beta,
        top_k=3,
        renormalize=renormalize,
        sigmoid_selection=sigmoid_selection,
    )
    expected = _qb_reference(
        logits,
        qb_beta,
        top_k=3,
        renormalize=renormalize,
        sigmoid_selection=sigmoid_selection,
    )

    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])
    assert actual[0].dtype == torch.float32
    assert actual[1].dtype == torch.int32
    torch.testing.assert_close(logits, logits_before)
    torch.testing.assert_close(qb_beta, beta_before)


@pytest.mark.parametrize(
    ("sigmoid_selection", "expected_id"),
    [(False, 0), (True, 1)],
)
def test_quantile_balancing_uses_unbiased_logits_for_weights(
    sigmoid_selection: bool, expected_id: int
) -> None:
    """The score space decides the winner; the weight stays bias-free sigmoid.

    Legacy raw-logit selection keeps expert 0 (10 - 8 = 2 still wins), while
    sigmoid selection saturates near 1 so the same beta pushes expert 0 below
    expert 1.
    """
    logits = torch.tensor([[10.0, 1.0, -5.0]])
    qb_beta = torch.tensor([8.0, 0.5, 0.0])

    weights, ids = quantile_balancing_routing_native(
        logits, qb_beta, top_k=1, renormalize=False, sigmoid_selection=sigmoid_selection
    )

    assert ids.item() == expected_id
    torch.testing.assert_close(
        weights, torch.sigmoid(logits[:, expected_id : expected_id + 1])
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("sigmoid_selection", [True, False])
@torch.inference_mode()
def test_quantile_balancing_compiled_matches_reference(sigmoid_selection: bool) -> None:
    torch._dynamo.reset()
    logits = torch.randn(7, 13, device="cuda")
    qb_beta = torch.randn(13, device="cuda")

    actual = quantile_balancing_routing(
        logits, qb_beta, top_k=4, renormalize=True, sigmoid_selection=sigmoid_selection
    )
    expected = _qb_reference(
        logits, qb_beta, top_k=4, renormalize=True, sigmoid_selection=sigmoid_selection
    )

    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        (None, "sigmoid"),
        ("sigmoid", "sigmoid"),
        ("average", "sigmoid"),
        ("histogram", "sigmoid"),
        ("legacy", "legacy"),
        ("legacy_average", "legacy"),
        ("marin_histogram", "legacy"),
        ("marin_exact", "legacy"),
    ],
)
def test_quantile_balancing_method_resolution(stored, expected: str) -> None:
    config = SimpleNamespace()
    if stored is not None:
        config.moe_router_quantile_balancing_method = stored

    assert apertus2.resolve_quantile_balancing_method(config) == expected


def test_quantile_balancing_method_rejects_unknown_values() -> None:
    config = SimpleNamespace(moe_router_quantile_balancing_method="softmax")

    with pytest.raises(ValueError, match="'sigmoid' or 'legacy'"):
        apertus2.resolve_quantile_balancing_method(config)


def test_apertus2_moe_wires_qb_latent_and_shared_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {"projections": []}

    class FakeGate(nn.Module):
        def __init__(self, **kwargs) -> None:
            super().__init__()
            captured["gate"] = kwargs
            self.output_size = kwargs["output_size"]

        def forward(self, hidden_states: torch.Tensor):
            logits = hidden_states.new_zeros(
                (hidden_states.shape[0], self.output_size), dtype=torch.float32
            )
            return logits, None

    class FakeProjection(nn.Identity):
        def __init__(self, **kwargs) -> None:
            super().__init__()
            captured["projections"].append(kwargs)

    class FakeSharedExpert(nn.Identity):
        def __init__(self, **kwargs) -> None:
            super().__init__()
            captured["shared"] = kwargs

    class FakeExperts(nn.Module):
        def forward(self, hidden_states, router_logits):
            captured["expert_inputs"] = (hidden_states, router_logits)
            return hidden_states

    def make_experts(**kwargs):
        captured["experts"] = kwargs
        return FakeExperts()

    monkeypatch.setattr(apertus2, "GateLinear", FakeGate)
    monkeypatch.setattr(apertus2, "ReplicatedLinear", FakeProjection)
    monkeypatch.setattr(apertus2, "Apertus2MLP", FakeSharedExpert)
    monkeypatch.setattr(apertus2, "FusedMoEFactory", make_experts)

    config = SimpleNamespace(
        hidden_size=4,
        hidden_act="sssglu",
        n_routed_experts=5,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=3,
        moe_latent_size=2,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        use_quantile_balancing=True,
    )
    moe = apertus2.Apertus2MoE(
        config,
        parallel_config=SimpleNamespace(
            use_sequence_parallel_moe=False,
            enable_eplb=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        ),
        prefix="model.layers.1.mlp",
    )
    gate_args = captured["gate"]
    expert_args = captured["experts"]

    assert gate_args["out_dtype"] == torch.float32
    assert gate_args["force_fp32_compute"] is True
    assert [args["output_size"] for args in captured["projections"]] == [2, 4]
    assert captured["shared"]["reduce_results"] is False
    assert captured["shared"]["is_sequence_parallel"] is False
    assert expert_args["is_sequence_parallel"] is False
    assert expert_args["hidden_size"] == 2
    assert expert_args["activation"] == "sssglu"
    assert expert_args["shared_experts"] is moe.shared_experts
    assert expert_args["routed_input_transform"] is moe.latent_down_proj
    assert expert_args["routed_output_transform"] is moe.latent_up_proj
    assert expert_args["routed_scaling_factor"] == 2.5
    assert expert_args["apply_routed_scale_to_output"] is True
    assert expert_args["router_logits_dtype"] == torch.float32
    assert moe.gate.qb_beta.dtype == torch.float32
    assert "e_score_correction_bias" not in dict(moe.gate.named_buffers())

    routing_call = {}

    def fake_routing(**kwargs):
        routing_call.update(kwargs)
        return torch.ones(1, 2), torch.zeros(1, 2, dtype=torch.int32)

    monkeypatch.setattr(apertus2, "quantile_balancing_routing", fake_routing)
    router_logits = torch.randn(1, 5)
    expert_args["custom_routing_function"](
        hidden_states=torch.randn(1, 2),
        gating_output=router_logits,
        topk=2,
        renormalize=True,
    )
    assert routing_call == {
        "logits": router_logits,
        "qb_beta": moe.gate.qb_beta,
        "top_k": 2,
        "renormalize": True,
        "sigmoid_selection": True,
    }

    hidden_states = torch.randn(6, 4)
    assert moe(hidden_states).shape == hidden_states.shape
    expert_hidden, expert_logits = captured["expert_inputs"]
    assert expert_hidden.shape == (6, 4)
    assert expert_logits.shape == (6, 5)


def test_apertus2_moe_rejects_non_qb_routing() -> None:
    with pytest.raises(ValueError, match="only QB routing"):
        apertus2.Apertus2MoE(SimpleNamespace(use_quantile_balancing=False))


@pytest.mark.parametrize(
    ("qb_method", "expected"),
    [
        (None, True),
        ("histogram", True),
        ("legacy", False),
        ("legacy_average", False),
    ],
)
def test_apertus2_moe_forwards_selection_space_to_routing(
    monkeypatch: pytest.MonkeyPatch,
    qb_method: str | None,
    expected: bool,
) -> None:
    captured: dict[str, Any] = {}
    moe = _make_stubbed_moe(
        monkeypatch,
        sequence_parallel=False,
        captured=captured,
        qb_method=qb_method,
    )
    assert moe.qb_sigmoid_selection is expected

    routing_call: dict[str, Any] = {}

    def fake_routing(**kwargs):
        routing_call.update(kwargs)
        return torch.ones(1, 2), torch.zeros(1, 2, dtype=torch.int32)

    monkeypatch.setattr(apertus2, "quantile_balancing_routing", fake_routing)
    captured["experts"]["custom_routing_function"](
        hidden_states=torch.randn(1, 4),
        gating_output=torch.randn(1, 5),
        topk=2,
        renormalize=True,
    )
    assert routing_call["sigmoid_selection"] is expected


def _make_stubbed_moe(
    monkeypatch: pytest.MonkeyPatch,
    *,
    sequence_parallel: bool,
    captured: dict[str, Any],
    qb_method: str | None = None,
) -> apertus2.Apertus2MoE:
    """Build an Apertus2MoE whose gate/shared/experts are shape-preserving fakes."""

    class FakeGate(nn.Module):
        def __init__(self, **kwargs) -> None:
            super().__init__()
            self.output_size = kwargs["output_size"]

        def forward(self, hidden_states: torch.Tensor):
            logits = hidden_states.new_zeros(
                (hidden_states.shape[0], self.output_size), dtype=torch.float32
            )
            return logits, None

    class FakeShared(nn.Identity):
        def __init__(self, **kwargs) -> None:
            super().__init__()
            captured["shared"] = kwargs

    class FakeExperts(nn.Module):
        def forward(self, hidden_states, router_logits):
            captured["expert_tokens"] = hidden_states.shape[0]
            return hidden_states

    def make_experts(**kwargs):
        captured["experts"] = kwargs
        return FakeExperts()

    monkeypatch.setattr(apertus2, "GateLinear", FakeGate)
    monkeypatch.setattr(apertus2, "Apertus2MLP", FakeShared)
    monkeypatch.setattr(apertus2, "FusedMoEFactory", make_experts)

    config = SimpleNamespace(
        hidden_size=4,
        hidden_act="sssglu",
        n_routed_experts=5,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=3,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        use_quantile_balancing=True,
    )
    if qb_method is not None:
        config.moe_router_quantile_balancing_method = qb_method
    return apertus2.Apertus2MoE(
        config,
        parallel_config=SimpleNamespace(
            use_sequence_parallel_moe=sequence_parallel,
            enable_eplb=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        ),
        prefix="model.layers.1.mlp",
    )


def test_apertus2_moe_sequence_parallel_chunks_gathers_and_trims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SP forward must trim the gathered output to the pre-chunk token count."""
    captured: dict[str, Any] = {}
    moe = _make_stubbed_moe(monkeypatch, sequence_parallel=True, captured=captured)

    tp_size = 2

    def fake_chunk(hidden_states: torch.Tensor) -> torch.Tensor:
        captured["chunk_tokens"] = hidden_states.shape[0]
        pad_rows = -hidden_states.shape[0] % tp_size
        padded = torch.cat(
            [hidden_states, hidden_states.new_zeros(pad_rows, hidden_states.shape[1])]
        )
        return padded[: padded.shape[0] // tp_size]

    def fake_all_gather(tensor: torch.Tensor, dim: int) -> torch.Tensor:
        assert dim == 0
        captured["gathered_tokens"] = tensor.shape[0]
        return torch.cat([tensor, torch.full_like(tensor, 7.0)])

    monkeypatch.setattr(apertus2, "sequence_parallel_chunk", fake_chunk)
    monkeypatch.setattr(apertus2, "tensor_model_parallel_all_gather", fake_all_gather)

    hidden_states = torch.randn(5, 4)
    output = moe(hidden_states)

    assert captured["chunk_tokens"] == 5
    assert captured["expert_tokens"] == 3
    assert captured["gathered_tokens"] == 3
    assert output.shape == (5, 4)
    torch.testing.assert_close(output[:3], hidden_states[:3])
    torch.testing.assert_close(output[3:], torch.full((2, 4), 7.0))


def test_apertus2_moe_without_sequence_parallel_skips_collectives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    moe = _make_stubbed_moe(monkeypatch, sequence_parallel=False, captured=captured)

    def forbidden(*args, **kwargs):
        raise AssertionError("collective must not run without sequence parallel")

    monkeypatch.setattr(apertus2, "sequence_parallel_chunk", forbidden)
    monkeypatch.setattr(apertus2, "tensor_model_parallel_all_gather", forbidden)

    hidden_states = torch.randn(5, 4)
    torch.testing.assert_close(moe(hidden_states), hidden_states)


@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_apertus2_moe_propagates_sequence_parallel_flag(
    monkeypatch: pytest.MonkeyPatch,
    sequence_parallel: bool,
) -> None:
    captured: dict[str, Any] = {}
    _make_stubbed_moe(
        monkeypatch, sequence_parallel=sequence_parallel, captured=captured
    )

    assert captured["shared"]["is_sequence_parallel"] is sequence_parallel
    assert captured["experts"]["is_sequence_parallel"] is sequence_parallel


@pytest.mark.parametrize(
    ("mlp_kwargs", "expected_disable_tp"),
    [
        ({}, False),
        ({"is_sequence_parallel": False}, False),
        ({"is_sequence_parallel": True}, True),
    ],
)
def test_apertus2_mlp_disable_tp_follows_sequence_parallel(
    default_vllm_config,
    monkeypatch: pytest.MonkeyPatch,
    mlp_kwargs: dict[str, Any],
    expected_disable_tp: bool,
) -> None:
    captured: list[dict[str, Any]] = []

    class FakeLinear(nn.Identity):
        def __init__(self, **kwargs) -> None:
            super().__init__()
            captured.append(kwargs)

    monkeypatch.setattr(apertus2, "MergedColumnParallelLinear", FakeLinear)
    monkeypatch.setattr(apertus2, "RowParallelLinear", FakeLinear)

    apertus2.Apertus2MLP(
        hidden_size=4,
        intermediate_size=3,
        hidden_act="sssglu",
        **mlp_kwargs,
    )

    assert [kwargs["disable_tp"] for kwargs in captured] == [expected_disable_tp] * 2


@pytest.mark.parametrize("sandwich", [False, True])
def test_merge_branch_with_residual_matches_reference(sandwich: bool) -> None:
    residual = torch.tensor([1.0, -2.0, 4.0])
    branch = torch.tensor([3.0, 5.0, -7.0])
    post_norm = (lambda value: value * 2.0 + 3.0) if sandwich else None

    actual = merge_branch_with_residual(
        residual, branch, residual_multiplier=0.25, post_norm=post_norm
    )
    normalized = post_norm(branch) if post_norm is not None else branch

    torch.testing.assert_close(actual, residual + 0.25 * normalized)


class _QKVProjection(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int,
        **kwargs,
    ) -> None:
        super().__init__()
        del hidden_size, kwargs
        self.output_size = (total_num_heads + 2 * total_num_kv_heads) * head_size

    def forward(self, hidden_states: torch.Tensor):
        values = torch.arange(self.output_size, dtype=hidden_states.dtype)
        return values.expand(hidden_states.shape[0], -1), None


class _OutputProjection(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    def forward(self, hidden_states: torch.Tensor):
        return hidden_states, None


class _ZeroGateProjection(nn.Module):
    def __init__(self, input_size: int, output_size: int, **kwargs) -> None:
        super().__init__()
        del kwargs
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, hidden_states: torch.Tensor):
        gate = hidden_states.new_zeros(hidden_states.shape[0], self.output_size)
        return gate, None


class _RecordingNorm(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return hidden_states


class _RecordingRoPE(nn.Module):
    def __init__(self, is_neox_style: bool) -> None:
        super().__init__()
        self.is_neox_style = is_neox_style
        self.calls = 0

    def forward(self, positions, query, key):
        self.calls += 1
        return query, key


class _RecordingAttention(nn.Module):
    def __init__(
        self, *args, per_layer_sliding_window: int | None = None, **kwargs
    ) -> None:
        super().__init__()
        self.sliding_window = per_layer_sliding_window

    def forward(self, query, key, value):
        return query


@pytest.fixture
def stub_apertus2_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(apertus2, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(apertus2, "QKVParallelLinear", _QKVProjection)
    monkeypatch.setattr(apertus2, "ColumnParallelLinear", _ZeroGateProjection)
    monkeypatch.setattr(apertus2, "RowParallelLinear", _OutputProjection)
    monkeypatch.setattr(apertus2, "RMSNorm", _RecordingNorm)
    monkeypatch.setattr(apertus2, "Attention", _RecordingAttention)
    monkeypatch.setattr(
        apertus2,
        "get_rope",
        lambda *args, **kwargs: _RecordingRoPE(kwargs["is_neox_style"]),
    )


@pytest.mark.parametrize(
    ("layer_idx", "expected_rope", "expected_window"),
    [(0, True, 513), (1, False, 513), (2, True, None), (3, False, None)],
)
def test_apertus2_attention_schedules_are_independent(
    stub_apertus2_attention: None,
    layer_idx: int,
    expected_rope: bool,
    expected_window: int | None,
) -> None:
    config = SimpleNamespace(
        head_dim=4,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "full_attention",
        ],
        no_rope_layers=[1, 0, 1, 0],
        sliding_window=513,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0},
    )
    attention = Apertus2Attention(
        config=config,
        hidden_size=8,
        num_heads=2,
        num_kv_heads=1,
        prefix=f"model.layers.{layer_idx}.self_attn",
    )

    assert attention.use_rope is expected_rope
    assert attention.attn.sliding_window == expected_window
    assert attention.rotary_emb.is_neox_style
    assert attention(torch.arange(2), torch.ones(2, 8)).shape == (2, 8)
    assert attention.rotary_emb.calls == int(expected_rope)


def test_apertus2_attention_output_gate_defaults_off(
    stub_apertus2_attention: None,
) -> None:
    config = SimpleNamespace(
        head_dim=4,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0},
    )
    attention = Apertus2Attention(
        config=config,
        hidden_size=8,
        num_heads=2,
        num_kv_heads=1,
        prefix="model.layers.0.self_attn",
    )

    assert attention.attention_output_gate is False
    assert not hasattr(attention, "g_proj")


def test_apertus2_attention_zero_gate_halves_pre_o_proj_output(
    stub_apertus2_attention: None,
) -> None:
    def build(attention_output_gate: bool) -> Apertus2Attention:
        config = SimpleNamespace(
            head_dim=4,
            rms_norm_eps=1e-5,
            rope_parameters={"rope_type": "default", "rope_theta": 10_000.0},
            attention_output_gate=attention_output_gate,
        )
        return Apertus2Attention(
            config=config,
            hidden_size=8,
            num_heads=2,
            num_kv_heads=1,
            prefix="model.layers.0.self_attn",
        )

    ungated = build(False)
    gated = build(True)
    assert gated.g_proj.input_size == 8
    assert gated.g_proj.output_size == 2 * 4

    positions = torch.arange(2)
    hidden_states = torch.ones(2, 8, dtype=torch.bfloat16)
    baseline = ungated(positions, hidden_states)
    gated_output = gated(positions, hidden_states)

    # sigmoid(0) = 0.5, and the stubbed o_proj is the identity.
    torch.testing.assert_close(gated_output, 0.5 * baseline)
    assert gated_output.dtype == hidden_states.dtype


def test_apertus2_decoder_layer_routes_parallel_config_only_to_moe(
    stub_apertus2_attention: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeMoE(nn.Identity):
        def __init__(self, **kwargs) -> None:
            super().__init__()
            captured["moe"] = kwargs

    class FakeMLP(nn.Identity):
        def __init__(self, **kwargs) -> None:
            super().__init__()
            captured["mlp"] = kwargs

    monkeypatch.setattr(apertus2, "Apertus2MoE", FakeMoE)
    monkeypatch.setattr(apertus2, "Apertus2MLP", FakeMLP)

    parallel_config = SimpleNamespace(use_sequence_parallel_moe=True)
    config = SimpleNamespace(
        hidden_size=8,
        residual_multiplier=1.0,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=3,
        hidden_act="sssglu",
        rms_norm_eps=1e-5,
        sandwich_norm=False,
        head_dim=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0},
        is_moe_layer=lambda layer_idx: layer_idx == 1,
    )

    for layer_idx in (0, 1):
        apertus2.Apertus2DecoderLayer(
            config,
            parallel_config=parallel_config,
            prefix=f"model.layers.{layer_idx}",
        )

    assert captured["moe"]["parallel_config"] is parallel_config
    assert "parallel_config" not in captured["mlp"]
    assert "is_sequence_parallel" not in captured["mlp"]


def _model_vllm_config(
    *,
    quant_config=None,
    dtype: torch.dtype = torch.bfloat16,
    tie_word_embeddings: bool = False,
):
    hf_config = SimpleNamespace(
        vocab_size=16,
        hidden_size=4,
        num_hidden_layers=2,
        rms_norm_eps=1e-5,
        tie_word_embeddings=tie_word_embeddings,
        embedding_multiplier=1.0,
        n_routed_experts=4,
        n_shared_experts=1,
        n_group=1,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config, dtype=dtype),
        cache_config=None,
        quant_config=quant_config,
        parallel_config=SimpleNamespace(
            use_sequence_parallel_moe=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        ),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
    )


def test_apertus2_model_rejects_fp16_dtype() -> None:
    with pytest.raises(ValueError, match="requires BF16 model dtype"):
        apertus2.Apertus2Model(vllm_config=_model_vllm_config(dtype=torch.float16))


@pytest.mark.parametrize("quantization", ["none", "online", "offline"])
def test_apertus2_model_forwards_quantization_config(monkeypatch, quantization) -> None:
    from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8Static128BlockSym,
    )

    quant_config = {
        "none": None,
        "online": OnlineQuantizationConfig(
            QuantizationConfigArgs(moe=QuantSpec(weight=kFp8Static128BlockSym))
        ),
        "offline": Fp8Config(
            is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
        ),
    }[quantization]
    received = []

    class FakeEmbedding(nn.Module):
        def __init__(self, *args, quant_config=None, **kwargs):
            super().__init__()
            received.append(quant_config)

    class FakeLayer(nn.Module):
        def __init__(self, *, quant_config, **kwargs):
            super().__init__()
            received.append(quant_config)

    def fake_make_layers(num_layers, layer_fn, *, prefix):
        layers = nn.ModuleList(layer_fn(f"{prefix}.{idx}") for idx in range(num_layers))
        return 0, num_layers, layers

    monkeypatch.setattr(
        apertus2,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(apertus2, "VocabParallelEmbedding", FakeEmbedding)
    monkeypatch.setattr(apertus2, "make_layers", fake_make_layers)
    monkeypatch.setattr(apertus2, "RMSNorm", lambda *args, **kwargs: nn.Identity())
    model = apertus2.Apertus2Model(
        vllm_config=_model_vllm_config(quant_config=quant_config),
        layer_type=FakeLayer,
    )

    assert model.quant_config is quant_config
    assert len(received) == 3  # Embedding and both decoder layers.
    assert all(config is quant_config for config in received)


@pytest.mark.parametrize("tied", [True, False])
def test_apertus2_lm_head_ties_and_loader_skips_when_tied(
    monkeypatch, tied: bool
) -> None:
    config = _model_vllm_config(tie_word_embeddings=tied)

    embed_tokens = nn.Module()
    tied_head = nn.Module()

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = embed_tokens
            self.layers = nn.ModuleList()
            self.make_empty_intermediate_tensors = lambda *a, **k: None

    class FakeLMHead(nn.Module):
        last: "FakeLMHead | None" = None

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            self.tied_to: Any = None
            FakeLMHead.last = self

        def tie_weights(self, embed: Any) -> Any:
            self.tied_to = embed
            return tied_head

    class FakeLoader:
        # Tied lm_head aliases are skipped by AutoWeightsLoader itself.
        def __init__(self, module: Any) -> None:
            pass

        def load_weights(self, weights: Any, mapper: Any = None) -> set[str]:
            return set()

    monkeypatch.setattr(
        apertus2.Apertus2ForCausalLM,
        "_init_model",
        lambda self, **kwargs: FakeModel(),
    )
    monkeypatch.setattr(apertus2, "ParallelLMHead", FakeLMHead)
    monkeypatch.setattr(apertus2, "LogitsProcessor", lambda vocab_size: nn.Module())
    monkeypatch.setattr(
        apertus2, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
    )
    monkeypatch.setattr(apertus2, "AutoWeightsLoader", FakeLoader)
    monkeypatch.setattr(apertus2, "get_ep_group", lambda: SimpleNamespace(world_size=1))

    model = apertus2.Apertus2ForCausalLM(vllm_config=config)

    if tied:
        assert model.lm_head is tied_head
        assert FakeLMHead.last is not None
        assert FakeLMHead.last.tied_to is embed_tokens
    else:
        assert isinstance(model.lm_head, FakeLMHead)
        assert FakeLMHead.last is not None
        assert FakeLMHead.last.tied_to is None

    assert model.load_weights(iter([])) == set()


@pytest.mark.parametrize(
    ("checkpoint_name", "expected_name", "expected_shard_id"),
    [
        ("self_attn.q_proj.weight", "self_attn.qkv_proj.weight", "q"),
        ("self_attn.k_proj.weight", "self_attn.qkv_proj.weight", "k"),
        ("self_attn.v_proj.weight", "self_attn.qkv_proj.weight", "v"),
        ("self_attn.g_proj.weight", "self_attn.g_proj.weight", None),
        ("mlp.gate_proj.weight", "mlp.gate_up_proj.weight", 0),
        ("mlp.up_proj.weight", "mlp.gate_up_proj.weight", 1),
        (
            "mlp.shared_experts.gate_proj.weight",
            "mlp.shared_experts.gate_up_proj.weight",
            0,
        ),
        (
            "mlp.shared_experts.up_proj.weight",
            "mlp.shared_experts.gate_up_proj.weight",
            1,
        ),
        ("mlp.experts.7.gate_proj.weight", "mlp.experts.7.gate_proj.weight", None),
        ("mlp.gate.qb_beta", "mlp.gate.qb_beta", None),
    ],
)
def test_apertus2_weight_mapper(
    checkpoint_name: str,
    expected_name: str,
    expected_shard_id: str | int | None,
) -> None:
    checkpoint_weight = torch.empty(1)
    prefix = "model.layers.0."
    [(mapped_name, mapped_weight)] = list(
        apertus2.Apertus2ForCausalLM.hf_to_vllm_mapper.apply(
            [(prefix + checkpoint_name, checkpoint_weight)]
        )
    )

    assert mapped_name == prefix + expected_name
    assert mapped_weight is checkpoint_weight
    assert getattr(mapped_weight, "shard_id", None) == expected_shard_id


# ---------------------------------------------------------------------------
# KDA (Kimi Delta Attention) layers
# ---------------------------------------------------------------------------


def _kda_hf_config(**overrides: Any) -> SimpleNamespace:
    """The flat hfconverter contract for a 2-layer model: layer 0 KDA, 1 softmax."""
    fields: dict[str, Any] = dict(
        hidden_size=32,
        rms_norm_eps=1e-6,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        gate_lower_bound=-5.0,
        linear_attn_output_gate_bias=True,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _kda_vllm_config(
    hf_config: SimpleNamespace,
    tp_size: int = 1,
    num_spec: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config, dtype=torch.bfloat16),
        cache_config=SimpleNamespace(
            mamba_cache_dtype="auto", mamba_ssm_cache_dtype="auto"
        ),
        quant_config=None,
        speculative_config=(
            SimpleNamespace(num_speculative_tokens=num_spec)
            if num_spec is not None
            else None
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size, use_sequence_parallel_moe=False
        ),
        additional_config={},
        compilation_config=SimpleNamespace(
            static_forward_context={}, mode=CompilationMode.NONE
        ),
    )


def test_kda_geometry_reads_flat_fields_and_rejects_bad_configs() -> None:
    assert apertus2.kda_layer_indices(_kda_hf_config()) == [0]
    assert apertus2.kda_layer_indices(SimpleNamespace()) == []
    assert apertus2.kda_geometry(_kda_hf_config()) == (2, 8, 4)

    with pytest.raises(ValueError, match="Apertus2ForCausalLM"):
        apertus2.kda_geometry(
            _kda_hf_config(layer_types=["full_attention", "full_attention"])
        )
    with pytest.raises(ValueError, match="linear_conv_kernel_dim"):
        apertus2.kda_geometry(_kda_hf_config(linear_conv_kernel_dim=None))
    with pytest.raises(ValueError, match="linear_num_key_heads"):
        apertus2.kda_geometry(_kda_hf_config(linear_num_key_heads=4))
    with pytest.raises(ValueError, match="linear_key_head_dim"):
        apertus2.kda_geometry(_kda_hf_config(linear_key_head_dim=16))


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("num_spec", [None, 3])
def test_kda_state_classmethods_match_calculators(
    tp_size: int, num_spec: int | None
) -> None:
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateCopyFuncCalculator,
        MambaStateShapeCalculator,
    )

    cls = apertus2.Apertus2KDAForCausalLM
    vllm_config = _kda_vllm_config(_kda_hf_config(), tp_size=tp_size, num_spec=num_spec)

    assert cls.get_mamba_state_shape_from_config(
        vllm_config
    ) == MambaStateShapeCalculator.kda_state_shape(
        tp_size, 2, 8, conv_kernel_size=4, num_spec=num_spec or 0
    )
    assert cls.get_mamba_state_dtype_from_config(vllm_config) == (
        torch.bfloat16,
        torch.float32,
    )
    assert (
        cls.get_mamba_state_copy_func()
        == MambaStateCopyFuncCalculator.kda_state_copy_func()
    )

    softmax_only = _kda_vllm_config(
        _kda_hf_config(layer_types=["full_attention", "full_attention"])
    )
    with pytest.raises(ValueError, match="linear_attention"):
        cls.get_mamba_state_shape_from_config(softmax_only)


def test_remap_kda_checkpoint_keys_routes_only_kda_layers() -> None:
    kda_leaves = {
        "q_proj.weight": ("in_proj_qkvgfab.weight", 0),
        "k_proj.weight": ("in_proj_qkvgfab.weight", 1),
        "v_proj.weight": ("in_proj_qkvgfab.weight", 2),
        "f_a_proj.weight": ("in_proj_qkvgfab.weight", 3),
        "b_proj.weight": ("in_proj_qkvgfab.weight", 4),
        "q_conv1d.weight": ("conv1d.weight", 0),
        "k_conv1d.weight": ("conv1d.weight", 1),
        "v_conv1d.weight": ("conv1d.weight", 2),
        # Pass-through leaves already carry the vLLM module names.
        "f_b_proj.weight": ("f_b_proj.weight", None),
        "g_a_proj.weight": ("g_a_proj.weight", None),
        "g_b_proj.weight": ("g_b_proj.weight", None),
        "g_b_proj.bias": ("g_b_proj.bias", None),
        "A_log": ("A_log", None),
        "dt_bias": ("dt_bias", None),
        "o_norm.weight": ("o_norm.weight", None),
        "o_proj.weight": ("o_proj.weight", None),
    }
    softmax_leaves = {
        "q_proj.weight": ("qkv_proj.weight", "q"),
        "k_proj.weight": ("qkv_proj.weight", "k"),
        "v_proj.weight": ("qkv_proj.weight", "v"),
        "g_proj.weight": ("g_proj.weight", None),
        "o_proj.weight": ("o_proj.weight", None),
    }
    expected: dict[str, tuple[str, Any]] = {}
    for leaf, (target, shard) in kda_leaves.items():
        expected[f"model.layers.0.self_attn.{leaf}"] = (
            f"model.layers.0.self_attn.{target}",
            shard,
        )
    for leaf, (target, softmax_shard) in softmax_leaves.items():
        expected[f"model.layers.1.self_attn.{leaf}"] = (
            f"model.layers.1.self_attn.{target}",
            softmax_shard,
        )
    expected["model.layers.0.mlp.gate_proj.weight"] = (
        "model.layers.0.mlp.gate_up_proj.weight",
        0,
    )
    expected["model.embed_tokens.weight"] = ("model.embed_tokens.weight", None)

    tensors = {name: torch.empty(1) for name in expected}
    remapped = apertus2.remap_kda_checkpoint_keys(iter(tensors.items()), kda_layers={0})
    mapped = list(apertus2.Apertus2KDAForCausalLM.hf_to_vllm_mapper.apply(remapped))

    assert len(mapped) == len(expected)
    for (source, tensor), (final_name, weight) in zip(tensors.items(), mapped):
        assert weight is tensor, source
        assert (final_name, getattr(weight, "shard_id", None)) == expected[source], (
            source
        )


def test_apertus2_decoder_layer_dispatches_kda_by_layer_types(
    stub_apertus2_attention: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[dict[str, Any]] = []

    class FakeKDA(nn.Module):
        def __init__(self, config: Any, vllm_config: Any, prefix: str) -> None:
            super().__init__()
            built.append(
                {"config": config, "vllm_config": vllm_config, "prefix": prefix}
            )

        def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor):
            return 3.0 * hidden_states

    class FakeMLP(nn.Identity):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__()

    monkeypatch.setattr(apertus2, "Apertus2KDAAttention", FakeKDA)
    monkeypatch.setattr(apertus2, "Apertus2MLP", FakeMLP)

    config = SimpleNamespace(
        hidden_size=8,
        residual_multiplier=0.5,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=3,
        hidden_act="sssglu",
        rms_norm_eps=1e-5,
        sandwich_norm=True,
        head_dim=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0},
        is_moe_layer=lambda layer_idx: False,
        layer_types=["linear_attention", "full_attention"],
    )
    vllm_config = object()

    kda_layer = apertus2.Apertus2DecoderLayer(
        config, prefix="model.layers.0", vllm_config=vllm_config
    )
    softmax_layer = apertus2.Apertus2DecoderLayer(
        config, prefix="model.layers.1", vllm_config=vllm_config
    )

    assert isinstance(kda_layer.self_attn, FakeKDA)
    assert isinstance(softmax_layer.self_attn, Apertus2Attention)
    assert built == [
        {
            "config": config,
            "vllm_config": vllm_config,
            "prefix": "model.layers.0.self_attn",
        }
    ]

    # Norms are identity stubs: x -> x + 0.5 * 3x -> (2.5x) + 0.5 * (2.5x).
    hidden_states = torch.ones(2, 8)
    out = kda_layer(torch.arange(2), hidden_states)
    torch.testing.assert_close(out, 3.75 * hidden_states)

    with pytest.raises(ValueError, match="vllm_config"):
        apertus2.Apertus2DecoderLayer(config, prefix="model.layers.0")


def test_apertus2_for_causal_lm_refuses_kda_layer_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _model_vllm_config()
    config.model_config.hf_config.layer_types = ["linear_attention", "full_attention"]

    def fail_init_model(self, **kwargs: Any) -> None:
        raise AssertionError("the guard must fire before any layer is built")

    monkeypatch.setattr(apertus2.Apertus2ForCausalLM, "_init_model", fail_init_model)

    with pytest.raises(ValueError, match="Apertus2KDAForCausalLM"):
        apertus2.Apertus2ForCausalLM(vllm_config=config)


def test_apertus2_kda_architecture_registration() -> None:
    from vllm.config import CompilationConfig
    from vllm.model_executor.models.registry import ModelRegistry

    assert "Apertus2KDAForCausalLM" in ModelRegistry.get_supported_archs()
    assert apertus2.Apertus2KDAForCausalLM.is_hybrid is True
    assert apertus2.Apertus2KDAForCausalLM.has_inner_state is True
    assert not hasattr(apertus2.Apertus2ForCausalLM, "is_hybrid")
    assert issubclass(apertus2.Apertus2KDAForCausalLM, apertus2.Apertus2ForCausalLM)
    packed = apertus2.Apertus2KDAForCausalLM.packed_modules_mapping
    assert packed["in_proj_qkvgfab"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "f_a_proj",
        "b_proj",
    ]
    assert packed["conv1d"] == ["q_conv1d", "k_conv1d", "v_conv1d"]
    assert "in_proj_qkvgfab" not in apertus2.Apertus2ForCausalLM.packed_modules_mapping

    # The KDA core must be a splitting op or piecewise cudagraphs would capture
    # it with stale attention metadata.
    assert "vllm::apertus2_kda_attention_core" in CompilationConfig._attention_ops
    assert hasattr(torch.ops.vllm, "apertus2_kda_attention_core")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="dist_init needs NCCL")
@pytest.mark.parametrize("gate_bias", [True, False])
@pytest.mark.parametrize("per_channel", [True, False])
def test_apertus2_kda_attention_layer_matches_frozen_contract(
    dist_init: None, gate_bias: bool, per_channel: bool
) -> None:
    hf_config = _kda_hf_config(
        linear_attn_output_gate_bias=gate_bias,
        linear_attn_a_log_per_channel=per_channel,
    )
    vllm_config = _kda_vllm_config(hf_config)
    prefix = "model.layers.0.self_attn"

    layer = apertus2.Apertus2KDAAttention(hf_config, vllm_config, prefix=prefix)

    # Geometry: q/k/v [H*D], f_a [D] (replicated), beta [H], then zero rows that pad
    # the row to a multiple of 16 for Hopper GEMMs (58 -> 64); packed fp32 conv.
    assert layer.in_proj_qkvgfab.output_sizes == [16, 16, 16, 8, 2, 6]
    assert layer.in_proj_padding == 6
    assert not layer.in_proj_qkvgfab.weight.data[58:].any()
    assert tuple(layer.conv1d.weight.shape) == (48, 1, 4)
    assert layer.conv1d.weight.dtype == torch.float32
    assert layer.use_full_rank_gate is False
    assert layer.gate_lower_bound == -5.0 and layer.use_safe_gate
    assert layer.o_norm.eps == 1e-6 and layer.o_norm.activation == "sigmoid"
    assert (layer.g_b_proj.bias is not None) is gate_bias
    assert vllm_config.compilation_config.static_forward_context[prefix] is layer

    a_log_size = 16 if per_channel else 2
    expected_a_log = torch.arange(a_log_size, dtype=torch.bfloat16) / 16
    assert layer.A_log.shape == (a_log_size,)
    layer.A_log.weight_loader(layer.A_log, expected_a_log)
    assert torch.equal(layer.A_log.data, expected_a_log.float())
    with pytest.raises(ValueError, match="A_log expects"):
        layer.A_log.weight_loader(layer.A_log, torch.zeros(2 if per_channel else 16))

    # The flattened channel layout is head-major, so TP shards whole heads.
    layer.tp_rank = 1
    shard = nn.Parameter(torch.empty(a_log_size // 2))
    layer.A_log.weight_loader(shard, expected_a_log)
    assert torch.equal(shard.data, expected_a_log[a_log_size // 2 :].float())
    layer.tp_rank = 0

    # The layer and the model-level classmethods must size the cache alike.
    cls = apertus2.Apertus2KDAForCausalLM
    assert layer.get_state_shape() == cls.get_mamba_state_shape_from_config(vllm_config)
    assert layer.get_state_dtype() == cls.get_mamba_state_dtype_from_config(vllm_config)

    # conv1d: AutoWeightsLoader passes no shard id, so it rides on the tensor.
    conv_weight = layer.conv1d.weight
    k_conv = torch.arange(16 * 4, dtype=torch.float32).view(16, 4)
    k_conv.shard_id = 1
    conv_weight.weight_loader(conv_weight, k_conv)
    assert torch.equal(conv_weight.data[16:32, 0, :], k_conv)
    v_conv = -torch.arange(16 * 4, dtype=torch.float32).view(16, 1, 4)
    conv_weight.weight_loader(conv_weight, v_conv, 2)  # Kimi-style positional call
    assert torch.equal(conv_weight.data[32:48], v_conv)
    with pytest.raises(ValueError, match="shard id"):
        conv_weight.weight_loader(conv_weight, torch.zeros(16, 4))

    # in_proj: the merged linear's own load_weights forwards the tensor's
    # shard id positionally, which is what the f_a replication trick keys on.
    f_a_w = torch.randn(8, 32)
    f_a_w.shard_id = 3
    beta_w = torch.randn(2, 32)
    beta_w.shard_id = 4
    loaded = list(
        layer.in_proj_qkvgfab.load_weights([("weight", beta_w), ("weight", f_a_w)])
    )
    assert loaded == ["weight", "weight"]
    assert torch.equal(layer.in_proj_qkvgfab.weight.data[48:56], f_a_w)
    assert torch.equal(layer.in_proj_qkvgfab.weight.data[56:58], beta_w)
    assert not layer.in_proj_qkvgfab.weight.data[58:].any()

    # AutoWeightsLoader invokes the parameter loader without a positional shard id.
    # Preserve the id attached by remap_kda_checkpoint_keys in that path too.
    layer.in_proj_qkvgfab.weight.data.zero_()
    layer.in_proj_qkvgfab.weight.weight_loader(layer.in_proj_qkvgfab.weight, beta_w)
    assert torch.equal(layer.in_proj_qkvgfab.weight.data[56:58], beta_w)

    if gate_bias:
        bias = layer.g_b_proj.bias
        assert tuple(bias.shape) == (16,)
        expected = torch.arange(16, dtype=bias.dtype)
        bias.weight_loader(bias, expected)
        assert torch.equal(bias.data, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="dist_init needs NCCL")
def test_apertus2_kda_attention_without_gate_lower_bound_uses_softplus_decay(
    dist_init: None,
) -> None:
    layer = apertus2.Apertus2KDAAttention(
        _kda_hf_config(gate_lower_bound=None),
        _kda_vllm_config(_kda_hf_config()),
        prefix="model.layers.0.self_attn",
    )
    assert layer.gate_lower_bound is None
    assert layer.use_safe_gate is False


# ---------------------------------------------------------------------------
# embedding_norm & residual_gate (PreAffine + ResidualGate)
# ---------------------------------------------------------------------------


def _megatron_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    ).to(x.dtype)


def _megatron_residual_gate(
    residual: torch.Tensor,
    hidden: torch.Tensor,
    gate: torch.Tensor,
    temperature: float,
    eps: float,
) -> torch.Tensor:
    w = gate.float() / temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=eps))
    return (alpha * residual.float() + beta * hidden.float()).to(residual.dtype)


class _NativeRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _megatron_rmsnorm(x, self.weight, self.eps)


class _ScaleBranch(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(hidden_size))

    def forward(self, *args: torch.Tensor, **kwargs: torch.Tensor) -> torch.Tensor:
        x = kwargs.get("hidden_states", args[-1] if args else None)
        assert x is not None
        return (x.float() * self.scale.float()).to(x.dtype)


def test_apertus2_residual_gate_and_version_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for bad_t, bad_eps in [(None, 1e-3), (0.0, 1e-3), (0.3, None), (0.3, 1.0)]:
        with pytest.raises(ValueError):
            apertus2.Apertus2ResidualGate(8, temperature=bad_t, eps=bad_eps)
    for bad_ver in ("0.5", True):
        with pytest.raises(
            ValueError, match="Unsupported apertus2_architecture_version"
        ):
            _build_arch_model(
                monkeypatch,
                hf_overrides={"apertus2_architecture_version": bad_ver},
                num_layers=1,
            )


def test_apertus2_pre_affine_and_residual_gate_match_megatron() -> None:
    torch.manual_seed(0)
    x = torch.randn(6, 8, dtype=torch.bfloat16)
    h = torch.randn(6, 8, dtype=torch.bfloat16)

    pre_affine = apertus2.Apertus2PreAffine(8).to(torch.bfloat16)
    pre_affine.weight.data.copy_(
        torch.tensor([0.01, -1.5, 3.25, 128.0, -0.004, 1.0, 0.5, -16.0])
    )
    assert torch.equal(
        pre_affine(x), (x.float() * pre_affine.weight.float()).to(x.dtype)
    )

    gate_mod = apertus2.Apertus2ResidualGate(8, temperature=0.3, eps=1e-3)
    gate_mod.gate.data = gate_mod.gate.data.to(torch.bfloat16)
    assert list(gate_mod.state_dict()) == ["gate"]
    assert gate_mod._alpha.dtype == torch.float32

    # Includes a large positive gate (12.0) that hits the min=eps clamp.
    loaded = torch.tensor(
        [-5.0, -0.6, 0.0, 0.15, 0.6, 2.0, 4.0, 12.0], dtype=torch.bfloat16
    )
    gate_mod.gate.weight_loader(gate_mod.gate, loaded)
    assert torch.equal(
        gate_mod(x, h), _megatron_residual_gate(x, h, gate_mod.gate, 0.3, 1e-3)
    )
    assert torch.isclose(gate_mod._alpha[-1], torch.tensor(1e-3**0.5), atol=1e-7)

    # Dummy-weight overwrite + refresh_coefficients() updates cached buffers.
    gate_mod.gate.data.copy_(torch.full((8,), 1.5, dtype=torch.bfloat16))
    gate_mod.refresh_coefficients()
    assert torch.equal(
        gate_mod(x, h), _megatron_residual_gate(x, h, gate_mod.gate, 0.3, 1e-3)
    )


def _build_arch_model(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hf_overrides: dict[str, Any],
    pp_rank: int = 0,
    pp_size: int = 1,
    num_layers: int = 2,
    hidden_size: int = 8,
    vocab_size: int = 16,
) -> apertus2.Apertus2ForCausalLM:
    is_first, is_last = pp_rank == 0, pp_rank == pp_size - 1

    class FakeEmbed(nn.Module):
        def __init__(self, n: int, d: int, **kw: Any) -> None:
            super().__init__()
            del kw
            self.weight = nn.Parameter(torch.zeros(n, d))

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return nn.functional.embedding(ids, self.weight)

    def fake_make_layers(n_layers: int, layer_fn: Any, *, prefix: str):
        per = n_layers // pp_size
        start, end = pp_rank * per, (n_layers if is_last else (pp_rank + 1) * per)
        layers = nn.ModuleList(
            layer_fn(f"{prefix}.{i}") if start <= i < end else apertus2.PPMissingLayer()
            for i in range(n_layers)
        )
        return start, end, layers

    monkeypatch.setattr(
        apertus2,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=is_first, is_last_rank=is_last),
    )
    monkeypatch.setattr(apertus2, "get_ep_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(apertus2, "VocabParallelEmbedding", FakeEmbed)
    monkeypatch.setattr(apertus2, "ParallelLMHead", FakeEmbed)
    monkeypatch.setattr(apertus2, "LogitsProcessor", lambda vocab_size: nn.Module())
    monkeypatch.setattr(apertus2, "RMSNorm", _NativeRMSNorm)
    monkeypatch.setattr(
        apertus2, "Apertus2Attention", lambda *a, **kw: _ScaleBranch(hidden_size)
    )
    monkeypatch.setattr(
        apertus2, "Apertus2MLP", lambda *a, **kw: _ScaleBranch(hidden_size)
    )
    monkeypatch.setattr(apertus2, "make_layers", fake_make_layers)

    hf = {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 16,
        "hidden_act": "sssglu",
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "embedding_multiplier": hidden_size**0.5,
        "residual_multiplier": 0.5,
        "sandwich_norm": True,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "n_group": 1,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10_000.0},
        "is_moe_layer": lambda idx: False,
        **hf_overrides,
    }
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(**hf), dtype=torch.bfloat16
        ),
        cache_config=None,
        quant_config=None,
        parallel_config=SimpleNamespace(
            use_sequence_parallel_moe=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        ),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
    )
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        return apertus2.Apertus2ForCausalLM(vllm_config=vllm_cfg)
    finally:
        torch.set_default_dtype(old_dtype)


def _make_arch_weights(
    *,
    num_layers: int,
    hidden_size: int = 8,
    vocab_size: int = 16,
    embedding_norm: bool = False,
    residual_gate: bool = False,
) -> list[tuple[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(42)
    rand = lambda *s: torch.randn(s, generator=gen, dtype=torch.bfloat16)  # noqa: E731
    weights = [
        ("model.embed_tokens.weight", rand(vocab_size, hidden_size)),
        ("model.norm.weight", rand(hidden_size).abs() + 0.5),
        ("lm_head.weight", rand(vocab_size, hidden_size)),
    ]
    if embedding_norm:
        weights.append(("model.embed_norm.weight", rand(hidden_size)))
    if residual_gate:
        weights.append(("model.norm_pre_affine.weight", rand(hidden_size).abs() + 0.2))
    for i in range(num_layers):
        p = f"model.layers.{i}"
        weights.extend(
            [
                (f"{p}.self_attn.scale", rand(hidden_size)),
                (f"{p}.mlp.scale", rand(hidden_size)),
                (f"{p}.attention_layernorm.weight", rand(hidden_size).abs() + 0.5),
                (f"{p}.feedforward_layernorm.weight", rand(hidden_size).abs() + 0.5),
                (
                    f"{p}.post_attention_layernorm.weight",
                    torch.where(rand(hidden_size) < 0, -1.0, 1.0).to(torch.bfloat16),
                ),
                (
                    f"{p}.post_feedforward_layernorm.weight",
                    torch.where(rand(hidden_size) < 0, -1.0, 1.0).to(torch.bfloat16),
                ),
            ]
        )
        if residual_gate:
            weights.extend(
                [
                    (f"{p}.attention_pre_affine.weight", rand(hidden_size).abs() + 0.2),
                    (
                        f"{p}.feedforward_pre_affine.weight",
                        rand(hidden_size).abs() + 0.2,
                    ),
                    (f"{p}.post_attention_residual_gate.gate", rand(hidden_size)),
                    (f"{p}.post_feedforward_residual_gate.gate", rand(hidden_size)),
                ]
            )
    return weights


def test_apertus2_decoder_layer_v04_matches_megatron(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full v0.4 layer math, frozen +/-1 post-norms, and unused residual_mult."""
    v04_cfg = dict(
        apertus2_architecture_version="0.4",
        residual_gate=True,
        residual_gate_temperature=0.3,
        residual_gate_eps=1e-3,
        residual_multiplier=0.25,
    )
    m1 = _build_arch_model(monkeypatch, hf_overrides=v04_cfg, num_layers=1)
    m2 = _build_arch_model(
        monkeypatch, hf_overrides={**v04_cfg, "residual_multiplier": 9.0}, num_layers=1
    )
    weights = _make_arch_weights(num_layers=1, residual_gate=True)
    m1.load_weights(weights)
    m2.load_weights(weights)

    layer = m1.model.layers[0]
    x = torch.randn(4, 8, dtype=torch.bfloat16)
    pos = torch.arange(4)
    actual = layer(pos, x)

    # Megatron TransformerLayer step-by-step reference.
    eps = 1e-5
    attn_in = _megatron_rmsnorm(
        (x.float() * layer.attention_pre_affine.weight.float()).to(x.dtype),
        layer.attention_layernorm.weight,
        eps,
    )
    attn_out = _megatron_rmsnorm(
        layer.self_attn(pos, attn_in), layer.post_attention_layernorm.weight, eps
    )
    mid = _megatron_residual_gate(
        x, attn_out, layer.post_attention_residual_gate.gate, 0.3, 1e-3
    )
    mlp_in = _megatron_rmsnorm(
        (mid.float() * layer.feedforward_pre_affine.weight.float()).to(mid.dtype),
        layer.feedforward_layernorm.weight,
        eps,
    )
    mlp_out = _megatron_rmsnorm(
        layer.mlp(mlp_in), layer.post_feedforward_layernorm.weight, eps
    )
    expected = _megatron_residual_gate(
        mid, mlp_out, layer.post_feedforward_residual_gate.gate, 0.3, 1e-3
    )

    assert torch.equal(actual, expected)
    assert torch.equal(actual, m2.model.layers[0](pos, x))
    layer.post_attention_layernorm.weight.data.neg_()
    assert not torch.equal(layer(pos, x), expected)

    with pytest.raises(ValueError, match="sandwich_norm"):
        _build_arch_model(
            monkeypatch,
            hf_overrides={**v04_cfg, "sandwich_norm": False},
            num_layers=1,
        )


def test_apertus2_embedding_norm_matches_megatron_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify embed_norm runs right after embedding_multiplier."""
    eps, mult = 1e-2, 8**0.5
    model = _build_arch_model(
        monkeypatch,
        hf_overrides={
            "apertus2_architecture_version": "0.3",
            "embedding_norm": True,
            "rms_norm_eps": eps,
            "embedding_multiplier": mult,
        },
        num_layers=1,
    )
    model.model.end_layer = 0
    model.model.norm = nn.Identity()

    embed_w = torch.randn(16, 8, dtype=torch.bfloat16) * 0.05
    norm_w = torch.tensor([1.2, -0.8, 0.5, -1.5, 2.0, -0.3, 0.9, -1.1]).to(
        torch.bfloat16
    )
    model.load_weights(
        [("model.embed_tokens.weight", embed_w), ("model.embed_norm.weight", norm_w)]
    )

    ids = torch.tensor([1, 4, 7])
    actual = model(input_ids=ids, positions=torch.arange(3))
    raw = nn.functional.embedding(ids, embed_w)
    assert torch.equal(actual, _megatron_rmsnorm(raw * mult, norm_w, eps))
    assert not torch.allclose(actual, _megatron_rmsnorm(raw, norm_w, eps) * mult)


@pytest.mark.parametrize(
    ("embedding_norm", "residual_gate"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_apertus2_weight_loading_feature_matrix(
    monkeypatch: pytest.MonkeyPatch,
    embedding_norm: bool,
    residual_gate: bool,
) -> None:
    hf_overrides: dict[str, Any] = {
        "embedding_norm": embedding_norm,
        "residual_gate": residual_gate,
    }
    if residual_gate:
        hf_overrides.update(
            residual_gate_temperature=0.3,
            residual_gate_eps=1e-3,
            residual_multiplier=1.0,
        )
    model = _build_arch_model(monkeypatch, hf_overrides=hf_overrides, num_layers=2)
    weights = _make_arch_weights(
        num_layers=2, embedding_norm=embedding_norm, residual_gate=residual_gate
    )
    loaded = model.load_weights(weights)

    assert loaded == {name for name, _ in weights}
    assert hasattr(model.model, "embed_norm") is embedding_norm
    assert hasattr(model.model, "norm_pre_affine") is residual_gate

    if residual_gate:
        gate_mod = model.model.layers[0].post_attention_residual_gate
        new_gate = torch.full((8,), 1.25, dtype=torch.bfloat16)
        gate_mod.gate.data.copy_(new_gate)
        model.process_weights_after_loading()
        exp_a, exp_b = gate_mod.compute_coefficients(new_gate)
        assert torch.equal(gate_mod._alpha, exp_a)
        assert torch.equal(gate_mod._beta, exp_b)
    else:
        unexpected = (
            "model.norm_pre_affine.weight"
            if embedding_norm
            else "model.embed_norm.weight"
        )
        with pytest.raises(ValueError):
            model.load_weights([(unexpected, torch.ones(8, dtype=torch.bfloat16))])


@pytest.mark.parametrize(
    ("embedding_norm", "residual_gate"),
    [(True, False), (True, True), (False, True)],
)
def test_apertus2_pp_ranks_loading_and_forward_parity(
    monkeypatch: pytest.MonkeyPatch,
    embedding_norm: bool,
    residual_gate: bool,
) -> None:
    hf_overrides: dict[str, Any] = {
        "embedding_norm": embedding_norm,
        "residual_gate": residual_gate,
    }
    if residual_gate:
        hf_overrides.update(
            residual_gate_temperature=0.3,
            residual_gate_eps=1e-3,
            residual_multiplier=1.0,
        )
    weights = _make_arch_weights(
        num_layers=3, embedding_norm=embedding_norm, residual_gate=residual_gate
    )

    ref = _build_arch_model(monkeypatch, hf_overrides=hf_overrides, num_layers=3)
    ref.load_weights(weights)

    stages = []
    for rank in range(3):
        stage = _build_arch_model(
            monkeypatch,
            hf_overrides=hf_overrides,
            pp_rank=rank,
            pp_size=3,
            num_layers=3,
        )
        loaded = stage.load_weights(weights)
        stage.process_weights_after_loading()

        if embedding_norm:
            assert ("model.embed_norm.weight" in loaded) is (rank == 0)
            assert isinstance(stage.model.embed_norm, apertus2.PPMissingLayer) is (
                rank != 0
            )
        if residual_gate:
            assert ("model.norm_pre_affine.weight" in loaded) is (rank == 2)
            assert isinstance(stage.model.norm_pre_affine, apertus2.PPMissingLayer) is (
                rank != 2
            )
            assert f"model.layers.{rank}.post_attention_residual_gate.gate" in loaded
        stages.append(stage)

    ids, pos = torch.tensor([0, 3, 7, 12]), torch.arange(4)
    monkeypatch.setattr(
        apertus2,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    ref_out = ref(input_ids=ids, positions=pos)

    inter = None
    for rank, stage in enumerate(stages):
        monkeypatch.setattr(
            apertus2,
            "get_pp_group",
            lambda r=rank: SimpleNamespace(is_first_rank=r == 0, is_last_rank=r == 2),
        )
        out = stage(
            input_ids=ids if rank == 0 else None,
            positions=pos,
            intermediate_tensors=inter,
        )
        if rank < 2:
            assert isinstance(out, apertus2.IntermediateTensors)
            inter = out
        else:
            pp_out = out

    assert torch.equal(pp_out, ref_out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@torch.inference_mode()
def test_apertus2_pre_affine_and_residual_gate_torch_compile_fullgraph() -> None:
    torch._dynamo.reset()
    pre_affine = apertus2.Apertus2PreAffine(16).to(device="cuda", dtype=torch.bfloat16)
    pre_affine.weight.copy_(torch.randn(16, device="cuda", dtype=torch.bfloat16))
    gate = apertus2.Apertus2ResidualGate(16, temperature=0.3, eps=1e-3).to("cuda")
    gate.gate.data = gate.gate.data.to(torch.bfloat16)
    gate.gate.weight_loader(
        gate.gate, torch.randn(16, device="cuda", dtype=torch.bfloat16) * 2.0
    )

    x = torch.randn(8, 16, device="cuda", dtype=torch.bfloat16)
    branch = torch.randn(8, 16, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        torch.compile(pre_affine, fullgraph=True)(x), pre_affine(x), atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        torch.compile(gate, fullgraph=True)(x, branch),
        gate(x, branch),
        atol=0.0,
        rtol=0.0,
    )
