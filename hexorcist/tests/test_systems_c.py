"""Tests for the Systems-C & Crackme generator: disjointness, ASan/UBSan validity, and zero leakage."""

from hexorcist import factory, systems_c


def test_systems_c_train_and_eval_families_compile_pass_asan_and_stay_disjoint():
    train_recs, eval_recs, summary = systems_c.build_pack(train_per_family=1, eval_per_family=1, seed=0, workers=8)
    assert summary["train_rejected"] == []
    assert summary["eval_rejected"] == []
    assert summary["train_sources_kept"] == len(systems_c.TRAIN_GENERATORS)
    assert summary["eval_sources_kept"] == len(systems_c.EVAL_GENERATORS)
    assert summary["c_contamination_drops"] == 0
    assert summary["asm_contamination_drops"] == 0
    train_sigs = {factory.asm_signature(r.task.asm) for r in train_recs}
    eval_sigs = {factory.asm_signature(r.task.asm) for r in eval_recs}
    assert not (train_sigs & eval_sigs)
