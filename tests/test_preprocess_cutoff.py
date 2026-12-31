"""Check cutoff consistency for cached and externally linked neighbor lists."""

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
pytest.importorskip("pandas")
pytest.importorskip("matscipy")
pytest.importorskip("tqdm")

from mace_ictc.cli.preprocess import _merge_shard_h5
from mace_ictc.data import H5Dataset, collate_fn_h5, preprocessing


@pytest.fixture
def raw_data(tmp_path):
    pytest.importorskip("tables")
    # Only the pair (0, 2) crosses the cutoff between 5 and 6 Angstrom.
    atoms = [[x, 0., 0., 1, 0., 0., 0.] for x in (0., 1., 5.5)]
    preprocessing.save_set("train", [0], [atoms], [-3.], [0.], [[0.] * 9],
                           pbc_list=[[False] * 3], output_dir=tmp_path)
    return tmp_path / "processed_train.h5"


@pytest.mark.parametrize("old,new", [(5., 6.), (6., 5.)])
def test_changed_cutoff_rebuilds_edges_and_counts(raw_data, old, new):
    for radius in (old, new):
        preprocessing.save_to_h5_parallel("train", radius, 1, raw_data.parent)
        expected = {(0, 1), (1, 0), (1, 2), (2, 1)}
        if radius == 6.:
            expected.update({(0, 2), (2, 0)})
        with h5py.File(raw_data, "r") as f:
            g = f["sample_0"]
            assert set(zip(g["edge_src"][:], g["edge_dst"][:])) == expected
            assert f.attrs["max_radius"] == radius
        with np.load(str(raw_data) + ".counts.npz") as counts:
            assert counts["edge_counts"].tolist() == [len(expected)]


def test_same_cutoff_reuses_cache(raw_data, monkeypatch):
    preprocessing.save_to_h5_parallel("train", 5., 1, raw_data.parent)
    monkeypatch.setattr(preprocessing, "process_single_frame",
                        lambda args: pytest.fail("Rebuilt a matching neighbor list"))
    preprocessing.save_to_h5_parallel("train", 5., 1, raw_data.parent)


@pytest.mark.parametrize("stored", [None, np.nan, np.inf])
def test_unverifiable_cutoff_rebuilds_cache(raw_data, stored):
    preprocessing.save_to_h5_parallel("train", 5., 1, raw_data.parent)
    with h5py.File(raw_data, "r+") as f:
        del f.attrs["max_radius"]
        if stored is not None:
            f.attrs["max_radius"] = stored
    preprocessing.save_to_h5_parallel("train", 6., 1, raw_data.parent)
    with h5py.File(raw_data, "r") as f:
        assert f.attrs["max_radius"] == 6.
        assert len(f["sample_0/edge_src"]) == 6


def _shard(path, radius):
    with h5py.File(path, "w") as f:
        if radius is not None:
            f.attrs["max_radius"] = radius
        g = f.create_group("sample_0")
        g.create_dataset("pos", shape=(2, 3), dtype="f4")
        g.create_dataset("edge_src", data=[0, 1])
    return str(path)


@pytest.mark.parametrize("requested", [None, 6.])
def test_merge_preserves_verified_cutoff(tmp_path, requested):
    shards = [_shard(tmp_path / name, 6.) for name in ("a.h5", "b.h5")]
    out = str(tmp_path / "processed_train.h5")
    assert _merge_shard_h5(shards, out, max_radius=requested) == 2
    dataset = H5Dataset("train", tmp_path, expected_max_radius=6.)
    assert dataset.h5_max_radius == 6.
    with h5py.File(out, "r") as f:
        assert isinstance(f.get("sample_1", getlink=True), h5py.ExternalLink)
        assert f["sample_1"].file.attrs["max_radius"] == 6.


@pytest.mark.parametrize("requested,first,second", [
    (6., 5., 5.), (6., 6., 5.), (None, 6., 5.),
    (6., 6., None), (None, 6., np.nan), (6., 6., np.inf),
])
def test_bad_shard_rejected_before_overwriting_output(tmp_path, requested, first, second):
    shards = [_shard(tmp_path / "a.h5", first), _shard(tmp_path / "b.h5", second)]
    out = tmp_path / "processed_train.h5"
    out.write_bytes(b"previous output")
    with pytest.raises(ValueError, match="max_radius"):
        _merge_shard_h5(shards, str(out), max_radius=requested)
    assert out.read_bytes() == b"previous output"


@pytest.mark.parametrize("masks", [(False, False), (False, True), (True, True)])
def test_merge_stress_counts_and_legacy_links(tmp_path, masks):
    shards = []
    for i, labelled in enumerate(masks):
        path = _shard(tmp_path / f"shard_{i}.h5", 6.)
        with h5py.File(path, "r+") as f:
            f.attrs["stress_mask_available"] = True
            f.attrs["num_stress_labels"] = int(labelled)
            # Zero stress is a valid label. Only the mask determines availability.
            f["sample_0"].create_dataset("stress", data=np.zeros((3, 3)))
            f["sample_0"].create_dataset("stress_mask", data=labelled)
        shards.append(path)
    out = str(tmp_path / "processed_train.h5")
    _merge_shard_h5(shards, out)
    dataset = H5Dataset("train", tmp_path)
    assert dataset.stress_mask_available
    assert dataset.num_stress_labels == sum(masks)
    assert dataset.has_stress_labels() == any(masks)

    # Older merges kept the links but omitted both summary attributes.
    with h5py.File(out, "r+") as f:
        del f.attrs["stress_mask_available"], f.attrs["num_stress_labels"]
    legacy = H5Dataset("train", tmp_path)
    assert legacy.num_stress_labels is None
    assert legacy.has_stress_labels() == any(masks)


@pytest.mark.parametrize("legacy_label", [False, True])
def test_mixed_legacy_shards_do_not_report_a_partial_count(tmp_path, legacy_label):
    shards = [_shard(tmp_path / name, 6.) for name in ("masked.h5", "legacy.h5")]
    for i, path in enumerate(shards):
        with h5py.File(path, "r+") as f:
            g = f["sample_0"]
            g["A"], g["y"], g["force"] = [1, 1], 0., np.zeros((2, 3))
            g["cell"], g["edge_dst"], g["edge_shifts"] = np.eye(3), [1, 0], np.zeros((2, 3))
            if i == 0 or legacy_label:
                g["stress"] = np.zeros((3, 3))
    with h5py.File(shards[0], "r+") as f:
        f.attrs["stress_mask_available"] = True
        f.attrs["num_stress_labels"] = 0
        f["sample_0"].create_dataset("stress_mask", data=False)
    _merge_shard_h5(shards, str(tmp_path / "processed_train.h5"))
    dataset = H5Dataset("train", tmp_path)
    assert dataset.num_stress_labels is None
    assert dataset.has_stress_labels() == legacy_label
    batch = collate_fn_h5([dataset[0], dataset[1]])
    assert batch[-1]["stress_mask"].tolist() == [False, legacy_label]


@pytest.mark.parametrize("count", [None, -1, 2, 0.5])
def test_invalid_stress_count_preserves_previous_merge(tmp_path, count):
    shard = _shard(tmp_path / "shard.h5", 6.)
    with h5py.File(shard, "r+") as f:
        f.attrs["stress_mask_available"] = True
        if count is not None:
            f.attrs["num_stress_labels"] = count
    out = tmp_path / "processed_train.h5"
    out.write_bytes(b"previous output")
    with pytest.raises(ValueError, match="num_stress_labels"):
        _merge_shard_h5([shard], str(out))
    assert out.read_bytes() == b"previous output"
