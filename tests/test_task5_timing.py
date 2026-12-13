"""Task 5 prediction-cutoff audit and Country sensitivity: date logic, isolation, nothing replaced."""

import numpy as np
import pandas as pd
import pytest

from src.classification import decision_tree_phase2 as dt2
from src.evaluation import task5_timing as timing
from src.utils.config import load_config
from tests import test_task5_decision_tree as dt_tests


def test_cutoff_counts_each_side_of_the_day_before_arrival():
    df = pd.DataFrame({
        "ArrivalDateYear": 2016, "ArrivalDateMonth": "March", "ArrivalDateDayOfMonth": 1,
        "LeadTime": [30, 30, 30, 5, 5, 0],
        "ReservationStatus": ["Canceled", "Canceled", "Canceled", "No-Show", "Check-Out", "Canceled"],
        # 2016 is a leap year: the cutoff is 29 February
        "ReservationStatusDate": ["2016-02-10", "2016-02-29", "2016-03-01", "2016-03-01", "2016-03-04", "2016-03-01"],
        "IsCanceled": [1, 1, 1, 1, 0, 1]})
    assert timing.days_before_arrival(df).tolist() == [20, 1, 0, 0, -3, 0]
    audit = timing.cutoff_audit(df)
    c = audit["cancellations"]
    assert (c["before_cutoff"], c["on_cutoff_day"], c["on_arrival_day"], c["after_arrival"]) == (1, 1, 2, 0)
    assert c["share_recorded_by_cutoff"] == 0.5 and c["dated_before_booking_creation"] == 0
    # already canceled by the cutoff (2 rows) or created on the arrival day (1 row) cannot be predicted at the cutoff
    assert timing.undecided_at_cutoff(df).tolist() == [False, False, True, True, True, False]
    assert audit["undecided_at_cutoff"]["rows"] == 3


@pytest.fixture
def saved(tmp_path):
    df = dt_tests.bookings()
    arrival = pd.Timestamp("2016-05-10")
    df["ArrivalDateYear"], df["ArrivalDateMonth"], df["ArrivalDateDayOfMonth"] = 2016, "May", 10
    df["ReservationStatus"] = np.where(df["IsCanceled"].eq(1), "Canceled", "Check-Out")
    df["ReservationStatusDate"] = np.where(np.arange(len(df)) % 2, arrival - pd.Timedelta(days=3), arrival)
    dt2.develop(df=df, root=tmp_path, t5=dt_tests.small_t5(), n_jobs=1)
    return df, tmp_path


def test_sensitivity_never_reads_test_rows_or_replaces_results(saved, monkeypatch):
    df, root = saved
    existing = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    seen = []
    original_fit, original_evaluate = timing.build_pipeline().__class__.fit, timing.evaluate

    def fit(self, X, y=None, **kw):
        seen.append(set(X.index))
        assert X["Country"].eq("Excluded").all()  # every model fitted here is trained without Country
        return original_fit(self, X, y, **kw)

    monkeypatch.setattr(timing.build_pipeline().__class__, "fit", fit)
    monkeypatch.setattr(timing, "evaluate", lambda p, X, y, t: seen.append(set(X.index)) or original_evaluate(p, X, y, t))
    audit, table = timing.run(df=df, root=root, n_jobs=1)
    train, validation, test = dt2.shared_split(df, df["IsCanceled"].astype(int), load_config())
    assert seen and all(rows.isdisjoint(test) for rows in seen)
    assert audit["rows"] == len(train) + len(validation)
    assert len(table) == 6 and table["case"].str.startswith("B: exploratory").sum() == 2
    assert all(path.read_bytes() == content for path, content in existing.items())
    with pytest.raises(RuntimeError, match="already exist"):
        timing.run(df=df, root=root, n_jobs=1)
