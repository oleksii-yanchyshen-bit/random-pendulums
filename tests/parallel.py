"""Run every test on all processors: python tests/parallel.py [number of processes].

The tests are dealt out like cards to separate processes. A run counts only if exactly
as many tests ran as unittest finds, so none can get lost.
"""

import os
import re
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def names(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from names(item)
        else:
            yield item.id()


def run(chunk):
    paths = [str(HERE.parent), str(HERE), os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))}
    return subprocess.run(
        [sys.executable, "-m", "unittest", "-v", *chunk],
        cwd=HERE.parent,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def main():
    start = time.monotonic()
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count() or 1
    sys.path[:0] = [str(HERE.parent), str(HERE)]
    # a file that cannot be imported becomes a test of its own and fails below
    tests = list(names(unittest.defaultTestLoader.discover(str(HERE))))
    deal = min(len(tests), 3 * jobs)  # more hands than processors, so nobody waits for a slow one
    ran, failed = 0, False
    with ThreadPoolExecutor(jobs) as pool:
        for done in pool.map(run, [tests[k::deal] for k in range(deal)]):
            print(done.stdout, end="", flush=True)
            ran += sum(int(n) for n in re.findall(r"^Ran (\d+) tests?", done.stdout, re.M))
            failed |= done.returncode != 0
    print(
        f"\n{ran} of {len(tests)} tests ran in {time.monotonic() - start:.0f} s on {jobs} processes"
    )
    if failed or not tests or ran != len(tests):
        sys.exit("FAILED")
    print("OK")


if __name__ == "__main__":
    main()
