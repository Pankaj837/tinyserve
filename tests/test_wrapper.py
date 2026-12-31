"""The Python wrapper and the README example, without a GPU."""
import re
import threading
import time

from src.tinyserve.engine import Engine
from src.tinyserve.export import ROOT


class FakeLib:
    """Stands in for the C library and notices two calls running at once."""

    def __init__(self):
        self.inside, self.most, self.freed = 0, 0, 0

    def ts_generate(self, *args):
        self.inside += 1
        self.most = max(self.most, self.inside)
        time.sleep(0.02)
        self.inside -= 1
        return 0

    def ts_free(self, h):
        self.freed += 1


def test_two_threads_take_turns_on_one_engine():
    e = Engine.__new__(Engine)
    e.lock, e.lib, e.h, e.max_seq = threading.RLock(), FakeLib(), 1, 512
    threads = [threading.Thread(target=e.generate, args=([1, 2], 4)) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert e.lib.most == 1
    e.close()
    e.close()
    assert e.lib.freed == 1


def test_readme_example_passes_plain_token_ids():
    """Without return_dict=False the pinned transformers returns a dictionary, which the engine cannot read."""
    code = re.search(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.S).group(1)
    compile(code, "README", "exec")
    assert "return_dict=False" in code
