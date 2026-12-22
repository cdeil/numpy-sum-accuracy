"""pyarrow: compute.sum on one array, with one thread."""
import pyarrow as pa
import pyarrow.compute as pc

from common import run

pa.set_cpu_count(1)


def compute_sum(x):
    array = pa.array(x)
    return lambda: pc.sum(array).as_py()


run("pyarrow", pa.__version__, [
    ("compute.sum()", "pairwise, blocks of 16", "plain", True, compute_sum),
])
