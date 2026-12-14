"""The mixture-of-experts settings, presets, and reading configs saved before they existed."""

from dataclasses import asdict

import pytest

from fishgpt.config import PRESETS, FishConfig, fish_m_moe, fish_s, fish_s_moe, saved_config

MOE_FIELDS = ("num_experts", "num_experts_per_tok", "moe_intermediate_size",
              "shared_expert_intermediate_size", "router_aux_loss_coef")


def test_moe_fields_default_to_dense():
    assert FishConfig().num_experts == 0 and fish_s().num_experts == 0


def test_moe_presets():
    s, m = fish_s_moe(), fish_m_moe()
    assert (s.hidden_size, s.num_layers, s.num_experts, s.num_experts_per_tok) == (512, 12, 64, 4)
    assert (s.moe_intermediate_size, s.shared_expert_intermediate_size) == (352, 352)
    assert (m.hidden_size, m.num_layers, m.moe_intermediate_size, m.shared_expert_intermediate_size) == (768, 16, 544, 544)
    assert s.router_aux_loss_coef == m.router_aux_loss_coef == 0.01
    assert "fish_s_moe" in PRESETS and "fish_m_moe" in PRESETS


@pytest.mark.parametrize("bad", [dict(num_experts=4, num_experts_per_tok=5, moe_intermediate_size=8),
                                 dict(num_experts=4, moe_intermediate_size=0),
                                 dict(num_experts=-1)])
def test_bad_moe_settings_are_refused(bad):
    with pytest.raises(ValueError):
        fish_s(**bad)


def test_an_old_saved_config_reads_as_dense():
    old = {k: v for k, v in asdict(fish_s()).items() if k not in MOE_FIELDS}
    assert saved_config(old) == asdict(fish_s())
