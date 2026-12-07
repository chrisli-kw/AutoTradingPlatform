"""Offline progress overhead benchmark; no workspace, accounts or market data."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
import argparse
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
import time
from types import ModuleType

from tqdm import tqdm
from runner import simulation_progress


def benchmark(bars=2_000_000, repeats=3):
    module = ModuleType('_progress_benchmark')
    module.tqdm = tqdm
    engine = type('Engine', (), {'__module__': module.__name__})()
    sys.modules[module.__name__] = module
    samples = {key: [] for key in ('direct_tqdm', 'previous_bridge', 'native_bridge')}
    checksums = set()
    with tempfile.TemporaryFile(mode='w+', encoding='utf-8') as terminal:
        def report(**event):
            terminal.write(json.dumps(event)+'\n')
            terminal.flush()

        def previous(iterable):
            started = last = time.perf_counter()
            current = 0
            for item in tqdm(iterable, file=terminal):
                yield item
                current += 1
                now = time.perf_counter()
                if now-last >= .1:
                    report(current=current, total=bars, elapsed=now-started)
                    last = now
            report(current=current, total=bars, elapsed=time.perf_counter()-started)

        def consume(iterator):
            total = 0
            for value in iterator:
                total += (value % 13)-6
            return total

        for repeat in range(repeats):
            order = list(samples)
            order = order[repeat % 3:]+order[:repeat % 3]
            for key in order:
                started = time.perf_counter()
                if key == 'direct_tqdm':
                    checksum = consume(tqdm(range(bars), file=terminal))
                elif key == 'previous_bridge':
                    checksum = consume(previous(range(bars)))
                else:
                    with simulation_progress(engine, report):
                        checksum = consume(module.tqdm(range(bars), file=terminal))
                samples[key].append(time.perf_counter()-started)
                checksums.add(checksum)
    del sys.modules[module.__name__]
    assert len(checksums) == 1, 'progress bridge changed iteration results'
    timings = {key: round(median(value), 6) for key, value in samples.items()}
    return dict(bars=bars, repeats=repeats, median_seconds=timings,
                bridge_seconds_saved=round(timings['previous_bridge']-timings['native_bridge'], 6),
                checksums_equal=True, scope='Synthetic iterator only; excludes strategy, datasets, Streamlit and browser rendering.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bars', type=int, default=2_000_000)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = benchmark(args.bars, args.repeats)
    output = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(output+'\n', encoding='utf-8')
    print(output)
