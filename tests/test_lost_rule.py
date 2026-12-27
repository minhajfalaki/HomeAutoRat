"""Which unaccepted map matches count towards 'lost' (perception/estimate.py, decision 114).

    .venv/Scripts/python.exe tests/test_lost_rule.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.estimate import lost_evidence


def test_contradictions_count_whatever_the_view():
    assert lost_evidence(NS(ok=True, reason="", n_points=3000), 10000)            # the filter rejected the fix
    assert lost_evidence(NS(ok=False, reason="implausible", n_points=3000), 10000)


def test_a_poor_fit_counts_only_from_a_full_view():
    for reason in ("fitness", "rmse"):
        assert lost_evidence(NS(ok=False, reason=reason, n_points=12000), 10000)
        assert not lost_evidence(NS(ok=False, reason=reason, n_points=6000), 10000)


def test_no_view_never_counts():
    for reason in ("few_points", "no_map"):
        assert not lost_evidence(NS(ok=False, reason=reason, n_points=20000), 10000)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print(f"{name}: OK")
