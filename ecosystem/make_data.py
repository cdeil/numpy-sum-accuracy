"""Write the three test arrays once, as raw little-endian float64.

nll      -log(density) of a Gaussian peak on an exponential background.
         All values are positive: condition number 1.
mixed    standard normal numbers, both signs.
illcond  values that cancel almost completely: condition number about 1e12.
"""
import json
import math
from fractions import Fraction

import numpy as np

from common import FOLDER

N = 1_000_000
SEED = 20260101


def nll(rng, n):
    width, share = 0.1, 0.1
    peak = rng.random(n) < share
    z = np.where(peak, rng.normal(0.5, width, n), rng.exponential(1.0, n))
    gauss = np.exp(-0.5 * ((z - 0.5) / width) ** 2) / (width * math.sqrt(2 * math.pi))
    # the exponential is not cut at z = 0; only the shape of the values matters here
    return -np.log(share * gauss + (1 - share) * np.exp(-z))


def mixed(rng, n):
    return rng.normal(size=n)


def illcond(rng, n):
    a = rng.normal(size=n // 2)
    x = np.concatenate([a, 1.6e-12 - a])
    rng.shuffle(x)
    return x


def exact_sum(x):
    """Exactly rounded sum with integers only, to check math.fsum."""
    mantissa, exponent = np.frexp(x)
    whole = (mantissa * 2.0**53).astype(np.int64).tolist()
    exponent = (exponent - 53).tolist()
    low = min(exponent)
    total = sum(m << (e - low) for m, e in zip(whole, exponent))
    return float(total * Fraction(2) ** low)


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    info_file = FOLDER / "data.json"
    if info_file.exists():
        info = json.loads(info_file.read_text())
        if info["n"] == N and info["seed"] == SEED:
            return
    info = {"n": N, "seed": SEED, "sets": {}}
    for i, make in enumerate((nll, mixed, illcond)):
        x = make(np.random.default_rng([SEED, i]), N).astype("<f8")
        exact = math.fsum(x)
        assert exact == exact_sum(x)
        x.tofile(FOLDER / f"{make.__name__}.f64")
        info["sets"][make.__name__] = {
            "exact": exact.hex(),
            "condition": math.fsum(np.abs(x)) / abs(exact),
            "min": float(x.min()),
            "max": float(x.max()),
        }
        print(make.__name__, info["sets"][make.__name__])
    info_file.write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
