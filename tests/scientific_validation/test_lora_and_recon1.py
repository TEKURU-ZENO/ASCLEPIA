"""Unit & scientific validation tests for native PyTorch LoRA/QLoRA and RECON1 diagnostics."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from engines.cellular_engine.advanced import (
    apply_human_media_constraints,
    detect_zero_carbon_atp_loop,
    ensure_human_atp_demand,
    load_bigg_json_model,
)
from engines.cellular_engine.metabolism import build_human_core_model, solve_fba
from training.trainers.lora import (
    LoRALinear,
    QLoRALinear,
    inject_lora_adapters,
    lora_trainable_summary,
    save_lora_state,
)

ROOT = Path(__file__).resolve().parents[2]


class TinyTransformerBlock(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.ffn = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.query(x) + self.key(x) + self.value(x))


def test_lora_and_qlora_injection_and_backprop(tmp_path: Path):
    for bits in (None, 8, 4):
        blk = TinyTransformerBlock(32)
        replaced = inject_lora_adapters(blk, target_names=("query", "key", "value"), r=4, alpha=8.0, quantize_bits=bits)
        assert len(replaced) == 3
        expected_cls = LoRALinear if bits is None else QLoRALinear
        assert isinstance(blk.query, expected_cls)

        summary = lora_trainable_summary(blk)
        assert summary["trainable_params"] > 0
        assert summary["trainable_params"] < summary["total_params"]

        x = torch.randn(4, 32)
        loss = blk(x).pow(2).mean()
        loss.backward()
        assert blk.query.lora_A.grad is not None
        assert blk.query.lora_B.grad is not None

        ckpt = save_lora_state(blk, tmp_path / f"lora_{bits}.pt", {"bits": bits})
        assert ckpt.exists()


def test_qlora_int4_range_and_zero_init_identity():
    lin = nn.Linear(16, 16)
    x = torch.randn(3, 16)
    ref = lin(x)
    ql = QLoRALinear(lin, r=4, bits=4, dropout=0.0)
    assert int(ql.q_weight.min()) >= -7 and int(ql.q_weight.max()) <= 7
    # Since lora_B is zero-initialized, initial forward matches dequantized base closely
    out = ql(x)
    assert torch.allclose(out, ref, atol=0.35)


def test_human_core_pasteur_effect_and_recon1_loop_diagnostic():
    # Core human model: aerobic ATP yield MUST dramatically exceed anaerobic fermentation yield!
    core = build_human_core_model()
    aer = solve_fba(core, objective_reaction_id="ATPM", bound_overrides={"EX_GLC": (0.0, 1.0), "EX_GLN": (0.0, 0.0), "EX_O2": (0.0, 10.0), "ATPM": (0.0, 100.0)})
    anaer = solve_fba(core, objective_reaction_id="ATPM", bound_overrides={"EX_GLC": (0.0, 1.0), "EX_GLN": (0.0, 0.0), "EX_O2": (0.0, 0.0), "ATPM": (0.0, 100.0)})
    assert aer["objective_value"] > anaer["objective_value"] * 5.0
    assert abs(anaer["objective_value"] - 2.0) < 1e-4  # exact 2 ATP / glucose fermentation!
    assert abs(anaer["fluxes"]["EX_LAC"] - 2.0) < 1e-4  # exact 2 lactate / glucose!

    recon_path = ROOT / "data" / "raw" / "real_world" / "bigg_RECON1.json"
    if recon_path.exists():
        recon = load_bigg_json_model(recon_path)
        with_atp, atp_id = ensure_human_atp_demand(recon)
        assert len(recon.genes) == 1905
        loop = detect_zero_carbon_atp_loop(with_atp, atp_id)
        assert loop["has_thermodynamic_atp_loop"] is True
        assert len(loop["top_loop_reactions"]) >= 1
