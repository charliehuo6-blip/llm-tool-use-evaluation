import pytest

from tooluse.grpo_doctor import inspect_groups


def group(**kwargs):
    return dict(schema_version=1, run_id="unit-fixture", group_id="0", rewards=[1, 1], **kwargs)


def test_absent_measurements_are_not_zero():
    r = inspect_groups([group()])
    assert r["groups"][0]["gradient_norm"] is None
    assert "NO_PARAMETER_CHANGE" not in r["findings"]
    assert "UPDATE_NOT_MEASURED" in r["findings"]


def test_zero_loss_does_not_hide_real_update():
    row = group(loss=0.0, gradient_norm=0.8, max_parameter_delta=0.001)
    row["rewards"] = [0, 1]
    r = inspect_groups([row])
    assert r["findings"] == {}
    assert r["informative_groups"] == 1


def test_equal_rewards_and_kl_gradient_are_distinct():
    r = inspect_groups([group(gradient_norm=0.8, max_parameter_delta=0.001)])
    assert "NO_REWARD_CONTRAST" in r["findings"]
    assert "GRADIENT_WITHOUT_REWARD_CONTRAST" in r["findings"]


def test_gradient_without_update_requires_both_measurements():
    r = inspect_groups([group(gradient_norm=1.0, max_parameter_delta=0.0)])
    assert "GRADIENT_WITHOUT_UPDATE" in r["findings"]


def test_advantage_mismatch_is_reported():
    r = inspect_groups([group(advantages=[-1, 1], advantage_normalization="sample_std_eps_1e-4")])
    assert r["findings"]["ADVANTAGE_MISMATCH"] == 1


@pytest.mark.parametrize(
    "key,value",
    [
        ("gradient_norm", -1),
        ("loss", float("nan")),
        ("generated_tokens", [1]),
        ("gradient_norm", True),
    ],
)
def test_invalid_telemetry_rejected(key, value):
    row = group()
    row[key] = value
    with pytest.raises(ValueError):
        inspect_groups([row])


def test_duplicate_groups_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        inspect_groups([group(), group()])


def test_other_normalizers_cannot_be_silently_compared():
    with pytest.raises(ValueError, match="normalization"):
        inspect_groups([group(advantages=[0, 0])])
