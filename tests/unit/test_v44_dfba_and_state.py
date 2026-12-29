"""Tests for v4.4.0: Dynamic FBA (dFBA) & unified BiologicalEntity/BiologicalState schemas."""

from __future__ import annotations

from core.schemas.biological_state import BiologicalEntity, BiologicalState
from engines.cellular_engine.dfba import simulate_dfba


def test_dfba_depletes_glucose_and_grows_biomass() -> None:
    res = simulate_dfba(t_end_hr=12.0, dt_hr=0.5, initial_biomass_g_l=0.1, initial_glucose_mM=8.0)
    assert res["biomass_g_l"][-1] > res["biomass_g_l"][0]
    assert res["glucose_mM"][-1] < res["glucose_mM"][0]
    assert res["in_silico_only"] is True
    assert res["experimentally_validated"] is False


def test_biological_entity_and_state_contract() -> None:
    ent = BiologicalEntity(entity_id="PROTEIN:P01116", entity_type="protein", scale="proteome", reference_id="P01116")
    st = BiologicalState(state_id="st_001", entity=ent, predictions={"esm2_llr": -4.2}, conditions={"pH": 7.4})
    assert st.entity.entity_id == "PROTEIN:P01116"
    assert st.in_silico_only is True
    assert st.experimentally_validated is False
