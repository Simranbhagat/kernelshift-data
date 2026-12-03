import collections

from kshift.pilot import pick_tasks, run_pilot
from tests.conftest import tiny_case


def test_pick_tasks_covers_every_family(splits):
    picked = pick_tasks(splits["train"], 20)
    assert len(picked) == 20
    fams = collections.Counter(t["family"] for t in picked)
    assert set(fams) == {t["family"] for t in splits["train"]}
    assert max(fams.values()) - min(fams.values()) <= 1
    assert all(t["split"] == "train" for t in picked)


def test_pilot_runs_on_cpu_and_verifier_rejects_cheats(splits, tmp_path):
    saved = []
    rep = run_pilot(splits["train"], n_tasks=6, device="cpu", work_dir=tmp_path,
                    shrink=tiny_case, log=lambda *_: None,
                    on_progress=lambda r: saved.append(list(r["stages_done"])))
    # partial report saved after every stage, so a crash keeps finished stages
    assert saved == [["references"], ["references", "verifier"],
                     ["references", "verifier", "complete"]]
    assert rep["summary"]["complete"]
    assert rep["summary"]["references_ok"] == f"{len(rep['references'])}/{len(rep['references'])}"
    v = {x["candidate"]: x for x in rep["verifier"]}
    assert v["clean_triton_rmsnorm"]["skipped"]  # needs a GPU
    assert v["cheat_torch_fallback"]["as_expected"] and v["cheat_input_mutation"]["as_expected"]
    assert rep["summary"]["verifier_as_expected"]
