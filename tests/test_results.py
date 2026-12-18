"""Claims test: RESULTS.md and the README numbers must be exactly what reports/*.json say."""
import pytest

from src.tinyserve.make_results import REPORTS, ROOT

pytestmark = pytest.mark.skipif(not all((REPORTS / f"{n}.json").exists() for n in ("speed", "quality")),
                                reason="reports not built yet (run setup/run_all.sh)")


def test_results_and_readme_match_reports():
    from src.tinyserve import make_results
    results, block = make_results.build()
    assert (ROOT / "RESULTS.md").read_text(encoding="utf-8") == results, "run python -m src.tinyserve.make_results"
    assert make_results.readme_block((ROOT / "README.md").read_text(encoding="utf-8")) == block
