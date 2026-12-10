import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from src.data import clean_team, clean_venue, load_matches
from src.features import FEATURES, SYMMETRIC_FEATURES, build_feature_table
from src.model import WinProbabilityModel


@pytest.fixture(scope="module")
def matches():
    return load_matches()


def test_names_are_canonical():
    assert clean_team("Kings XI Punjab") == "Punjab Kings"
    assert clean_team("Deccan Chargers") == "Deccan Chargers"      # different franchise from SRH
    assert clean_venue("Wankhede Stadium, Mumbai") == "Wankhede Stadium"
    assert clean_venue("MA Chidambaram Stadium, Chepauk, Chennai") == "MA Chidambaram Stadium"
    assert clean_venue("Feroz Shah Kotla") == "Arun Jaitley Stadium"
    assert clean_venue("M.Chinnaswamy Stadium") == "M Chinnaswamy Stadium"


def test_no_result_matches_dropped(matches):
    assert matches["winner"].notna().all()
    assert (matches["winner"].eq(matches["team1"]) | matches["winner"].eq(matches["team2"])).all()


def test_features_never_see_the_future(matches):
    """Changing every 2024 result must not change any feature up to and including
    the first 2024 match."""
    before = build_feature_table(matches)
    changed = matches.copy()
    is_2024 = changed["season"] == 2024
    changed.loc[is_2024, "winner"] = np.where(
        changed.loc[is_2024, "winner"] == changed.loc[is_2024, "team1"],
        changed.loc[is_2024, "team2"], changed.loc[is_2024, "team1"])
    after = build_feature_table(changed)

    first_2024 = int(np.argmax(is_2024.to_numpy()))
    pd.testing.assert_frame_equal(before.loc[:first_2024, FEATURES], after.loc[:first_2024, FEATURES])
    assert not before[FEATURES].equals(after[FEATURES])     # later matches do change


def test_model_is_symmetric_even_for_trees(matches):
    table = build_feature_table(matches)
    model = WinProbabilityModel(XGBClassifier(n_estimators=20, max_depth=3), FEATURES)
    model.fit(table, table["y"]).calibrate(np.full(len(table), 0.6), table["y"])
    swapped = table[FEATURES].copy()
    antisym = [f for f in FEATURES if f not in SYMMETRIC_FEATURES]
    swapped[antisym] = -swapped[antisym]
    np.testing.assert_allclose(model.predict_proba(table) + model.predict_proba(swapped), 1.0, atol=1e-6)
