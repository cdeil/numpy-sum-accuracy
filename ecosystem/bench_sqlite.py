"""SQLite through Python's sqlite3: sum() is compensated since 3.43, there is no plain sum."""
import sqlite3

from common import run


def table_sum(x):
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE t (x REAL)")
    connection.executemany("INSERT INTO t VALUES (?)", zip(x.tolist()))
    return lambda: connection.execute("SELECT sum(x) FROM t").fetchone()[0]


run("SQLite", sqlite3.sqlite_version, [
    ("sum(x)", "Neumaier", "neumaier", False, table_sum),
])
