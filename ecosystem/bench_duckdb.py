"""DuckDB: sum(x) and fsum(x) on an in-memory table, with one thread."""
import duckdb

from common import run


def query(function):
    def make(x):
        connection = duckdb.connect(config={"threads": 1})
        connection.register("numpy_x", {"x": x})
        connection.execute("CREATE TABLE t AS SELECT x FROM numpy_x")
        return lambda: connection.execute(f"SELECT {function}(x) FROM t").fetchone()[0]

    return make


run("DuckDB", duckdb.__version__, [
    ("sum(x)", "plain loop", "plain", True, query("sum")),
    ("fsum(x)", "Neumaier (TwoSum)", "neumaier", False, query("fsum")),
])
