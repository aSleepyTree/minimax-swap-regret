# Minimax Swap Regret with Full Information

**Zhen Zou** · December 17, 2026 · [Read the paper (PDF)](paper/main.pdf) · [LaTeX source](paper/main.tex)

At each round the learner chooses a distribution $p_t$ on $N$ actions and observes the entire loss vector $\ell_t\in[0,1]^N$. One map $F$ can redirect each action to a different destination in hindsight. The score uses the mixed probabilities directly and takes the maximum **inside** the expectation.

$$
\mathbb{E}\left[\max_{F:[N]\to[N]}\sum_{t=1}^T\sum_{i=1}^N p_t(i)
\bigl(\ell_t(i)-\ell_t(F(i))\bigr)\right].
$$

## Main theorem

For $N\ge 2$ and $T\ge 1$, put $A=1+\ln N$ and $J=1+\ln A$. The minimax **total** score satisfies

$$
\boxed{\displaystyle V(N,T)\asymp\min\left\{T,\frac{TJ}{1+\ln T},\sqrt{NT}\right\}.}
$$

The constants are universal. One oblivious distribution forces the lower bound against every learner. A deterministic mixed policy attains the upper bound even when the adversary sees the current distribution. For $N=1$ the value is zero.

With $T_\ast=N(A/J)^2$, the **average** regret has three regimes.

| Horizon | $V(N,T)/T$ up to universal factors |
| --- | --- |
| $1\le T\le N$ | $\min\{1,J/(1+\ln T)\}$ |
| $N\le T\le T_\ast$ | $J/A$ |
| $T\ge T_\ast$ | $\sqrt{N/T}$ |

* **Large action spaces.** As $\varepsilon\to0$ with $\varepsilon A/J\to\infty$, achieving average regret at most $\varepsilon$ takes $(\log N)^{\Theta(1/\varepsilon)}$ rounds. This rules out a uniform $\exp(O(1/\varepsilon))\,\mathrm{poly}(\log N)$ bound of fixed polynomial degree.
* **Long horizons.** The $O(\sqrt{NT})$ bound removes the $\sqrt{\log N}$ factor in the classical upper bound. It is a **non-constructive existence guarantee via minimax duality**. Efficient implementation remains open here.

## Reproduce the finite checks

Run from the repository root with Python 3, SciPy and mpmath. The reference versions are 3.11.2, 1.10.1 and 1.3.0, respectively.

```sh
cd verification && sha256sum -c SHA256SUMS && python3 -B verify.py
```

[Expected output](verification/VERIFICATION.txt) includes eight exact small-game certificates, two intentional negative controls, checks of the lower-bound construction, multiscale play and posterior inequalities. The nonlinear checks use 120-digit arithmetic with absolute tolerance $10^{-95}$. These finite tests supplement the analytic proofs.

[Scalar checks](verification/verify_constants.py) use the conservative lower coefficient $1/16000$, square-root coefficient $2^{19}$ and simultaneous upper coefficient $2^{21}$. Bounding gain by $d_t/2$ in the paper improves the square-root coefficient to $2^{18}$ while preserving all three conservative bounds.

To rebuild the paper with Tectonic, run `cd paper && tectonic main.tex`.

## Citation

```bibtex
@misc{zou2026minimax,
  author = {Zou, Zhen},
  title  = {Minimax Swap Regret with Full Information},
  year   = {2026},
  note   = {Preprint, version 1.0.0},
  url    = {https://github.com/aSleepyTree/minimax-swap-regret}
}
```
