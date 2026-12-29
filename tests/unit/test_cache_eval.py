import pytest

from evals.cache_eval import Pair, Scored, choose_threshold, load_pairs, rates


def scored(kind, similarity, guard=True, split="tuning"):
    pair = Pair(id="x", kind=kind, split=split, first="a", second="b")
    return Scored(pair, similarity, guard)


def test_the_dataset_is_balanced_and_split_in_half():
    pairs = load_pairs()
    for kind in ("same", "different"):
        for split in ("tuning", "measurement"):
            assert len([p for p in pairs if (p.kind, p.split) == (kind, split)]) == 10
    assert len({p.id for p in pairs}) == len(pairs) == 40


def test_the_threshold_is_the_lowest_one_above_every_unguarded_near_miss():
    pairs = [
        scored("same", 0.99),
        scored("same", 0.95),
        scored("different", 0.94),
        # The guard already keeps this one apart.
        scored("different", 0.995, guard=False),
    ]
    threshold = choose_threshold(pairs)
    assert 0.94 < threshold <= 0.95
    assert rates(pairs, threshold) == (2, 0)


def test_no_threshold_if_a_near_miss_is_closer_than_every_paraphrase():
    assert choose_threshold([scored("same", 0.95), scored("different", 0.97)]) is None


def test_a_paraphrase_the_guard_rejects_is_not_a_hit():
    assert rates([scored("same", 0.99, guard=False)], 0.9) == (0, 0)


def test_a_false_hit_is_counted():
    assert rates([scored("different", 0.99)], 0.9) == (0, 1)


def test_a_threshold_never_comes_from_the_measurement_half():
    with pytest.raises(ValueError, match="measurement"):
        choose_threshold([scored("same", 0.99, split="measurement")])
