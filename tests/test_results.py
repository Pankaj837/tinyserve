"""Claims test: RESULTS.md and the README numbers must be exactly what reports/*.json say."""
import pytest

from src.tinyserve.make_results import REPORTS, ROOT

pytestmark = pytest.mark.skipif(not all((REPORTS / f"{n}.json").exists() for n in ("speed", "quality", "fresh")),
                                reason="reports not built yet (run setup/run_all.sh)")


def test_results_and_readme_match_reports():
    from src.tinyserve import make_results
    results, block = make_results.build()
    assert (ROOT / "RESULTS.md").read_text(encoding="utf-8") == results, "run python -m src.tinyserve.make_results"
    assert make_results.readme_block((ROOT / "README.md").read_text(encoding="utf-8")) == block


def test_compare_finds_the_first_difference():
    pytest.importorskip("transformers")
    from src.tinyserve.fresh import compare
    assert compare([5, 6, 7], [1.0, 0.5, 0.1], [5, 6, 7]) == (3, None)
    assert compare([5, 6, 7], [1.0, 0.5, 0.1], [5, 9, 7]) == (1, 0.5)
    assert compare([5, 6, 7], [1.0, 0.5, 0.1], [5, 6]) == (2, 0.1)
