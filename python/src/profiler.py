import inspect
import json
import os
import re
import sys
from collections import defaultdict
from functools import partial, wraps
from pathlib import Path

from .graph_compiler import GpuRuntimeProfiler

_COLUMNS = ("kind", "name", "count", "min", "avg", "max", "total")


def profile(
    fn=None,
    *,
    name=None,
    file=None,
    dir=None,
    iters=None,
    warmup=None,
    flush_cache=None,
):
    """Profile the GPU runtime events of a function.

    Runs the function `warmup + iters` times and writes a JSON summary of the last
    `iters` runs to `file`, or to a file in `dir` named after the function, or prints
    it to stderr. `name` overrides the function name in the summary and the file name.
    `flush_cache` evicts the device cache before each run, including the warmup.
    The other defaults are taken from GC_GPURT_PROFILE_FILE,
    GC_GPURT_PROFILE_DIR, GC_GPURT_PROFILE_ITERS (1), GC_GPURT_PROFILE_WARMUP (0)
    and GC_GPURT_PROFILE_FLUSH (0).
    Only calls the function if GC_GPURT_PROFILE is not enabled.
    """
    if fn is None:
        return partial(
            profile,
            name=name,
            file=file,
            dir=dir,
            iters=iters,
            warmup=warmup,
            flush_cache=flush_cache,
        )

    # Callable objects, e.g. GpuModule, have no __qualname__
    named = fn if hasattr(fn, "__qualname__") else type(fn)

    @wraps(fn)
    def wrapper(*args, **kwargs):
        profiler = GpuRuntimeProfiler.get()
        if profiler is None or profiler.active:
            return fn(*args, **kwargs)

        measured = _count(iters, "GC_GPURT_PROFILE_ITERS", 1)
        skipped = _count(warmup, "GC_GPURT_PROFILE_WARMUP", 0)
        if measured < 1 or skipped < 0:
            raise ValueError("iters must be positive and warmup must be nonnegative")
        flush = flush_cache
        if flush is None:
            env = os.environ.get("GC_GPURT_PROFILE_FLUSH") or "0"
            flush = env.lower() not in ("0", "false")

        totals = []
        durations = defaultdict(list)
        for i in range(skipped + measured):
            result = None  # Free the previous result before the next run
            if flush:
                profiler.flush_cache()
            start = profiler.start()
            try:
                result = fn(*args, **kwargs)
            finally:
                stop, events = profiler.stop()
            if i >= skipped:
                totals.append(stop - start)
                for *key, begin, end in events:
                    durations[tuple(key)].append(end - begin)

        report = {
            "name": name or named.__qualname__,
            "iters": measured,
            "warmup": skipped,
            "total": totals,
            "events": sorted(
                (_summary(*key, times) for key, times in durations.items()),
                key=lambda event: event["total"],
                reverse=True,
            ),
        }
        if path := _path(named, name, file, dir):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2))
        else:
            print(_table(report), file=sys.stderr)
        return result

    return wrapper


def _count(value, env, default):
    return int(os.environ.get(env) or default) if value is None else value


def _summary(kind, name, times):
    total = sum(times)
    count = len(times)
    values = (kind, name, count, min(times), total // count, max(times), total)
    return dict(zip(_COLUMNS, values))


def _path(fn, name, file, dir):
    if not (file or dir):
        file = os.environ.get("GC_GPURT_PROFILE_FILE")
        dir = os.environ.get("GC_GPURT_PROFILE_DIR")
    if file:
        return Path(file)
    if dir:
        if not name:
            module = fn.__module__
            if module == "__main__":
                module = Path(inspect.getfile(inspect.unwrap(fn))).stem
            name = f"{module}.{fn.__qualname__}"
        # < and > are invalid in Windows file names
        name = re.sub(r"\.<locals>|[<>]", "", name)
        return Path(dir, f"{name}.json")
    return None


def _table(report):
    rows = [_COLUMNS, *(tuple(map(str, e.values())) for e in report["events"])]
    widths = [max(map(len, column)) for column in zip(*rows)]
    return "\n".join(
        [
            "{name}: iters={iters} warmup={warmup} total={total} ns".format(**report),
            *(
                "  ".join(
                    f"{cell:{align}{width}}"
                    for cell, align, width in zip(row, "<<>>>>>", widths)
                )
                for row in rows
            ),
        ]
    )
