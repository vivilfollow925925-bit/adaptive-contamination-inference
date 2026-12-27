# What can targeted deletion hide?

**Adaptive mean inference with trusted data** · Research preprint · 27 December 2026

[Paper](paper/inference.pdf) · [Source](paper/main.tex) · [Exact finite example](experiments/exact.py) · [Reference estimators](experiments/inference.py) · [中文说明](README.zh.md)

Imagine a narrow cluster of observations. Is it safe to report a short confidence interval? The answer depends on whether the corrupted locations were selected after inspecting the data. An adversary that knows where the extremes are can erase them.

## A concrete separation

Take 3,072 scalar observations, a variance bound of one, and a contamination allowance of $1/64$. Consider the **same observed law** of independent fair signs multiplied by $0.05$.

| Required scope of 95% coverage | What the paper proves on this law |
| --- | --- |
| Independently marked locations, with arbitrary values at those locations | An explicit honest interval has width at most **0.074** on every sample in the support. |
| Up to 48 replacements at locations selected after seeing the data | Every honest confidence set must have diameter greater than **0.2247** with probability greater than **0.894**. |

Both coverage requirements apply across the whole variance class in their respective models. These are finite-sample statements. The short interval does not have the second guarantee. The analytic proof is in Proposition 3. The [exact arithmetic checks](experiments/exact.py) use integer binomial sums, fractions and all 3,073 possible counts of positive observations.

## General result

The statistician knows a set of possible labels $i$, each with a centered norm moment order $1<p_i\le2$, scale $s_i$, independent marking probability $e_i$ and additional targeted allowance $0\le b_i\le e_i\le1/64$. There are $n$ untrusted and $m$ trusted observations. All initially come from the same law in a separable real Hilbert space. The adversary can see both samples. The trusted sample cannot be edited.

Write $\ell=\log(128/\delta)$, $t=\ell/\max(n,m)\le1/64$, $u=\ell/m$ with $u=\infty$ when $m=0$, and $f_i(x)=s_i x^{1-1/p_i}$. Define

$$q_i=\max(t,\min(e_i,u)),\qquad d_i=\max(t,\min(b_i,u)).$$

* **Point estimation.** For prescribed positive error weights $w_i$, the optimal simultaneous multiplier is comparable to $\sup_{i,j} f_i(q_j)/(w_i+w_j)$.
* **Honest confidence sets.** Put $h=\sup_i q_i$ and $H(x)=\sup_i f_i(x)$. The optimal high-probability diameter at label $j$ is comparable to

$$\max\{H(q_j),f_j(h),\sup_i f_i(d_i)\}.$$

One procedure achieves the entire diameter profile. The extra deletion term can change its order while the point profile stays the same. The theorems also hold within the ordinary independent mixture and pure adaptive replacement submodels. Constants are uniform over labels, sample sizes and dimension. The moment condition concerns the norm. For the second moment it controls the trace of the covariance.

## Reproduction

From the repository root with Python 3.10 or newer, run

```sh
python experiments/exact.py
python -m pip install -r requirements.txt
python check.py
```

The first command needs only the Python standard library. The full checker verifies manuscript and program hashes, reruns the exact comparisons and executes [numerical regression tests](experiments/test_inference.py) with NumPy. The [recorded run](verification.json) used Python 3.13 and NumPy 2.5.3. Run `pdflatex main.tex` twice from [paper](paper/) to typeset the paper.

For a scalar example, start Python in the `experiments` directory.

```python
import numpy as np
from inference import Label, point, ball, example_interval

sample = np.tile([-0.05, 0.05], 1536)
print(example_interval(sample))
menu = [Label(2, 1, 0, 0), Label(1.5, 1, 1/64, 1/128)]
print(point(sample, [], menu, [1, 1]))
center, radius = ball(sample, [], menu)
print(center, radius)
```

The small scalar example interval uses a separate test with fixed parameters. The profile-optimal construction has large universal constants and the reference code favors clarity over speed. It explicitly compares pilot centers. The numerical routines use floating point, treat relative differences up to $10^{-12}$ in majority radii as ties, and cannot certify rounding-sensitive boundary cases. The proofs in the paper use real arithmetic. The exact program certifies numerical inequalities, while the probability arguments are mathematical proofs.

## Status

AI assistance was used in developing the arguments, manuscript, code and separate internal review. These are research results awaiting external review. They carry no guarantee of priority or peer acceptance. [Research index](https://github.com/vivilfollow925925-bit/eureka-research)
