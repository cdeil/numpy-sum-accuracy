"""Replicate the table of duckdb/duckdb#2517: avg, sum, fsum and favg on 100M rows.

The pull request gives the query (SELECT SUM(d) FROM tbl) and the number of
rows. It does not give the machine, the number of threads or the values. Here:
an in-memory table of uniform random doubles, best of several runs.

Uses only the standard library and duckdb, so that it also runs with old
releases. Prints one JSON object per number of threads.
"""
import argparse
import json
import time

import duckdb

FUNCTIONS = ("avg", "sum", "fsum", "favg")
PROBES = ("(9007199254740992), (1), (1)", "(1), (1e100), (1), (-1e100)")  # see common.py


def measure(connection, function, repeats):
    query = f"SELECT {function}(d) FROM tbl"
    connection.execute(query).fetchone()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        connection.execute(query).fetchone()
        times.append(time.perf_counter() - start)
    return min(times)


def algorithm(connection):
    """Which kind of sum fsum really is, from two short sums."""
    kahan, neumaier = (
        connection.execute(f"SELECT fsum(d::DOUBLE) FROM (VALUES {p}) t(d)").fetchone()[0]
        for p in PROBES
    )
    return {(2.0**53 + 2, 0.0): "Kahan", (2.0**53 + 2, 2.0): "Neumaier"}.get(
        (kahan, neumaier), "unknown"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=float, default=1e7)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    rows = int(args.rows)

    connection = duckdb.connect()
    all_threads = connection.execute("SELECT current_setting('threads')").fetchone()[0]
    connection.execute("SET threads TO 1")
    connection.execute("SELECT setseed(0.42)").fetchone()
    connection.execute(f"CREATE TABLE tbl AS SELECT random() AS d FROM range({rows})")
    for threads in (1, int(all_threads)):
        connection.execute(f"SET threads TO {threads}")
        seconds = {f: measure(connection, f, args.repeats) for f in FUNCTIONS}
        print(json.dumps({
            "version": duckdb.__version__, "fsum_algorithm": algorithm(connection),
            "rows": rows, "threads": threads, "seconds": seconds,
        }), flush=True)


if __name__ == "__main__":
    main()
