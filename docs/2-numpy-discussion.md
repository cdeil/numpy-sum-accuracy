# What was discussed in NumPy

We read about 100 issues, pull requests and mailing-list threads (state of 2026-12-22).

**The request is open since 2017.** [numpy#8786](https://github.com/numpy/numpy/issues/8786) asks for a more accurate sum
with `axis`. [numpy#14909](https://github.com/numpy/numpy/issues/14909) asks the same for `cumsum`. Three more open issues
report wrong float32 means along an axis: [#8869](https://github.com/numpy/numpy/issues/8869),
[#20684](https://github.com/numpy/numpy/issues/20684), [#22956](https://github.com/numpy/numpy/issues/22956). We found 47
closed issues about the accuracy of sums, most of them closed as expected behavior or as a duplicate.

**The answer was never "no".** The latest statement of a maintainer is from
[April 2025](https://github.com/numpy/numpy/issues/8786#issuecomment-2821355785): "a reasonable request, but a hard one. A
new function would be the simplest thing probably." An option of `sum` or `mean` is harder, according to the same comment.

**Nobody has written it.** Pairwise summation came in 2013
([numpy#3685](https://github.com/numpy/numpy/pull/3685)). We found no pull request that adds a compensated sum.

**It was hard, but it became easier.** A compensated sum has to carry a second number, the correction, along the axis. NumPy
had no place for it. Since 2.6 a reduction can have several outputs
([numpy#31816](https://github.com/numpy/numpy/pull/31816)). `np.minmax` is the first function that uses this
([numpy#32231](https://github.com/numpy/numpy/pull/32231)). Our prototype has the same structure.

## Objections to expect

| Objection | Where | Our answer |
|---|---|---|
| The use case must be clear | [2017](https://github.com/numpy/numpy/issues/8786#issuecomment-286864207), [2026](https://github.com/numpy/numpy/pull/33064#issuecomment-6270376428) | [Many projects wrote their own](4-libraries.md); float32 along an axis; a reference to test other code |
| Too many functions in the namespace | [2026](https://mail.python.org/archives/list/numpy-discussion@python.org/message/CJQODLOCU4EX52XC2GMU42ODXD75XPXA/) | One function, no new method of `ndarray`, private ufunc |
| It is slower | [2017](https://github.com/numpy/numpy/issues/8786#issuecomment-286882826) | `np.sum` stays as it is |
| Reviewers have too much to do | [2026](https://github.com/numpy/numpy/issues/33779) | About 600 lines of code with tests; [size](6-prototype.md#size) |
| Use a package outside of NumPy | [2025](https://github.com/numpy/numpy/issues/29772#issuecomment-3342555343) | `accupy` is dormant and has the GPL. We found no maintained package with wheels and `axis` |

## Rules for a proposal

- New functions are announced on the mailing list first. Single functions do not need a NEP.
- NumPy has an [AI policy](https://numpy.org/devdocs/dev/ai_policy.html). AI help must be disclosed. Pull request
  descriptions, issues and comments must be written by a person, not by AI. The submitter must understand all of the code.
