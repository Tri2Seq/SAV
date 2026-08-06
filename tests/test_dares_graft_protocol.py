import copy

import pytest
import torch

from stereoanyvideo.evaluation.probe_dares_vda_graft import (
    RAW_FRAME_IDS,
    SEQUENCES,
    canonical_sha256,
    parse_split,
    selected_paths,
    verify_self_hash,
    with_self_hash,
)
from stereoanyvideo.models.core.dares_graft import (
    DIM,
    GROUP_CYCLE_ASSIGNMENT,
    LAYERS,
    apply_dares_graft,
    base_qkv,
    lora_delta,
    parameter_buffer_hashes,
    token_equivalence_error,
    validate_dares_inventory,
)


class FakeAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = torch.nn.Linear(DIM, 3 * DIM)


class FakeBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = FakeAttention()


class FakeBackbone(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            FakeBlock() for _ in range(LAYERS)
        )
        with torch.no_grad():
            for layer, block in enumerate(self.blocks):
                weight, bias = base_qkv(state, layer)
                block.attn.qkv.weight.copy_(weight)
                block.attn.qkv.bias.copy_(bias)


class FakeVDA(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.pretrained = FakeBackbone(state)


class FakeDepthNet(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.depthanything = FakeVDA(state)


class FakeSAV(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.depthnet = FakeDepthNet(state)
        self.register_buffer("sentinel", torch.arange(3))


@pytest.fixture(scope="module")
def dares_state():
    from stereoanyvideo.evaluation.probe_dares_vda_graft import (
        DARES_CHECKPOINT,
    )

    state = torch.load(
        DARES_CHECKPOINT, map_location="cpu", weights_only=True
    )
    validate_dares_inventory(state)
    return state


def test_group_cycle_direction_changes_only_q_and_v(dares_state):
    model = FakeSAV(dares_state)
    before = [
        block.attn.qkv.weight.detach().clone()
        for block in model.depthnet.depthanything.pretrained.blocks
    ]
    biases = [
        block.attn.qkv.bias.detach().clone()
        for block in model.depthnet.depthanything.pretrained.blocks
    ]
    apply_dares_graft(
        model, dares_state, GROUP_CYCLE_ASSIGNMENT, scale=1.0
    )
    for target, source in enumerate(GROUP_CYCLE_ASSIGNMENT):
        value = model.depthnet.depthanything.pretrained.blocks[
            target
        ].attn.qkv
        assert torch.equal(
            value.weight[:DIM],
            before[target][:DIM]
            + lora_delta(dares_state, source, "query"),
        )
        assert torch.equal(
            value.weight[DIM : 2 * DIM],
            before[target][DIM : 2 * DIM],
        )
        assert torch.equal(
            value.weight[2 * DIM :],
            before[target][2 * DIM :]
            + lora_delta(dares_state, source, "value"),
        )
        assert torch.equal(value.bias, biases[target])


def test_zero_graft_is_bitwise_identity_and_reentry_fails(dares_state):
    model = FakeSAV(dares_state)
    before = parameter_buffer_hashes(model)
    apply_dares_graft(model, dares_state, scale=0.0)
    assert parameter_buffer_hashes(model) == before
    with pytest.raises(RuntimeError, match="only be applied once"):
        apply_dares_graft(model, dares_state, scale=0.0)


def test_official_lora_operator_equals_merged_linear(dares_state):
    tokens = torch.linspace(-1.0, 1.0, 2 * 7 * DIM).reshape(2, 7, DIM)
    errors = [
        token_equivalence_error(
            dares_state, layer, projection, tokens
        )
        for layer in range(LAYERS)
        for projection in ("query", "value")
    ]
    assert max(errors) <= 2e-6


def test_canonical_self_hash_rejects_tampering():
    value = with_self_hash({"branch": "dares", "layers": list(range(12))})
    assert verify_self_hash(value) == value["canonical_sha256"]
    tampered = copy.deepcopy(value)
    tampered["branch"] = "native"
    with pytest.raises(RuntimeError, match="self-hash mismatch"):
        verify_self_hash(tampered)
    assert canonical_sha256({"a": 1, "b": 2}) == canonical_sha256(
        {"b": 2, "a": 1}
    )


def test_selected_rows_are_official_validation_rows():
    from stereoanyvideo.evaluation.probe_dares_vda_graft import SPLIT_ROOT

    validation = set(parse_split(SPLIT_ROOT / "val_files.txt"))
    train_folders = {
        row[0] for row in parse_split(SPLIT_ROOT / "train_files.txt")
    }
    for name, (folder, _, _) in SEQUENCES.items():
        assert folder not in train_folders
        rows = selected_paths(name, include_hashes=False)
        assert [row["official_row"][1] for row in rows] == list(
            RAW_FRAME_IDS
        )
        assert [row["processed_index"] for row in rows] == list(
            range(1, 21)
        )
        assert all(tuple(row["official_row"]) in validation for row in rows)
