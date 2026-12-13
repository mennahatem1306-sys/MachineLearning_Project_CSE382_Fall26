"""Task 5 quality control: shared reference distances, no fitting, no overwriting, no test rows."""

import numpy as np
import pytest

from src.classification import decision_tree_phase2 as dt2
from src.clustering import agglomerative_phase2 as agg2
from src.evaluation import task5_qc
from src.utils.config import load_config
from src.utils.task5 import task5_config
from tests import test_task5_agglomerative as agg_tests
from tests import test_task5_decision_tree as dt_tests


@pytest.fixture
def saved(tmp_path):
    df = dt_tests.bookings()
    df["ReservationStatus"] = np.where(df["IsCanceled"].eq(1), "Canceled", "Check-Out")
    df["Country"] = df["Country"].replace("A", "PRT")
    for column in ("TotalOfSpecialRequests", "RequiredCarParkingSpaces"):
        df[column] = np.arange(len(df)) % 2.0  # both groups present
    dt2.develop(df=df, root=tmp_path, t5=dt_tests.small_t5(), n_jobs=1)
    agg2.run(df=agg_tests.bookings(), root=tmp_path, t5=agg_tests.small_t5())
    return df, tmp_path


def test_qc_uses_saved_results_only(saved, monkeypatch):
    df, root = saved
    existing = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    read = []
    original = task5_qc.timing_evidence
    monkeypatch.setattr(task5_qc, "timing_evidence", lambda rows: read.append(set(rows.index)) or original(rows))
    distances, evidence, masked = task5_qc.run(df=df, root=root)  # any model fit raises inside run()

    for _, rows in distances.groupby("configuration"):
        assert tuple(rows["reference_distance"]) == task5_qc.REFERENCES
    assert distances.groupby("configuration")["is_native"].sum().eq(1).all()
    assert set(evidence) == set(task5_qc.TIMING) and len(masked) == 10
    test_rows = dt2.shared_split(df, df["IsCanceled"].astype(int), load_config())[2]
    assert read[0].isdisjoint(test_rows)
    assert all(path.read_bytes() == content for path, content in existing.items())
    with pytest.raises(RuntimeError, match="already exist"):
        task5_qc.run(df=df, root=root)


def test_qc_rejects_labels_that_do_not_reproduce_the_saved_score(saved):
    _, root = saved
    path = root / "outputs/task5/tables/task_5_agglomerative_cluster_labels.csv"
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0]] + [row.rsplit(",", 2)[0] + f",{i % 2},{i % 2}" for i, row in enumerate(lines[1:])]))
    with pytest.raises(RuntimeError, match="not reproduced"):
        task5_qc.reference_distances(root)


def test_reference_distances_cover_every_searched_metric():
    assert set(task5_qc.REFERENCES) == set(task5_config()["agglomerative"]["search"]["metric"])
