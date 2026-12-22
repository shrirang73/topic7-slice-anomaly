# Derivations

Full derivations of the formulas in `src/slicead/theory.py`. Section 9 lists the function and the test for each one. The notation follows [project_reference.md](project_reference.md).

## 1. Setting

Time runs in slots, with $n$ slots per reporting window. In slot $t$ the scheduler has capacity $C_t$ (bits), slice $j$ has weight $w_j$, and $W_t$ is the total weight of the slices that have data. While slice $j$ has data, it is served at the rate $w_j C_t / W_t$, so capacity that one slice does not need goes to the others (a work-conserving scheduler).

Write $h_t = W_t / C_t$. The **scheduler state** $H$ is the window average of $h_t$.

A **small slice** receives a Poisson number of packets per slot, with mean $\lambda_j$ and $L_j$ bits each, independent of $h$, and is served within the slot. $X_j$ is its mean packet delay in one window, in slots. A **heavy slice** (eMBB here) can stay backlogged for many slots.

$\mathrm{LRV}(Y)$ is the long-run variance: the sum of all autocovariances of $Y$, equal to $2\pi$ times its spectral density at frequency zero. For a vector, the same sum gives the long-run covariance matrix $\Omega$.

## 2. The delay of a small slice follows one common factor

**Result.** To first order in $1/n$,

```math
X_j = \kappa_j H + e_j, \qquad \kappa_j = \frac{L_j (1+\lambda_j)}{2 w_j},
```

where the noises $e_j$ are uncorrelated between slices and between windows, with variance

```math
D_j = \frac{\kappa_j^2\, \mathrm{E}[H^2]}{n (1+\lambda_j)^2}
\left[ \lambda_j + 2 + \frac{4\lambda_j^2 + 6\lambda_j + 1}{\lambda_j}\, \varepsilon \right].
```

Here $\varepsilon$ is the mean variance of $h_t$ within a window, divided by $\mathrm{E}[H^2]$.

**Derivation.** Drop the index $j$. Let $N_t$ be the number of packets that arrive in slot $t$. Their $L N_t$ bits are served at the rate $w C_t / W_t$, so on average they wait $L N_t h_t / (2w)$. Weighting each slot by its packets gives

```math
X = \frac{L}{2w} \cdot \frac{U}{V}, \qquad U = \sum_t N_t^2 h_t, \qquad V = \sum_t N_t .
```

Condition on the path $h$. For Poisson arrivals $\mathrm{E} N = \lambda$ and $a = \mathrm{E} N^2 = \lambda + \lambda^2$, so the ratio of the means of $U$ and $V$ is $(1+\lambda) H$. This gives $\kappa H$. The bias of the ratio is of order $1/n$.

For the variance, write $h_t = H + \eta_t$ with $\sum_t \eta_t = 0$ and linearise the ratio:

```math
\frac{U}{V} - (1+\lambda) H \approx \frac{1}{n\lambda} \sum_t
\left[ H \left( N_t^2 - (1+\lambda) N_t \right) + (N_t^2 - a)\, \eta_t \right].
```

The terms are independent between slots. The covariance of the two parts is a constant times $H \eta_t$ and sums to zero. With $\mathrm{Var}(N^2) = 4\lambda^3 + 6\lambda^2 + \lambda$ and $\mathrm{Cov}(N^2, N) = 2\lambda^2 + \lambda$,

```math
\mathrm{Var}\left( N^2 - (1+\lambda) N \right) = \lambda^3 + 2\lambda^2 .
```

Hence, with $m_2 = \frac{1}{n} \sum_t \eta_t^2$,

```math
\mathrm{Var}(X \mid h) \approx \frac{\kappa^2}{n (1+\lambda)^2}
\left[ (\lambda + 2) H^2 + \frac{4\lambda^2 + 6\lambda + 1}{\lambda}\, m_2 \right].
```

Averaging over $h$ gives $D_j$, since $\varepsilon = \mathrm{E}[m_2] / \mathrm{E}[H^2]$. Given $h$, the delays of different small slices, and of one slice in different windows, depend on separate independent packet counts, so the $e_j$ are uncorrelated.

## 3. The coupling of slices with one common factor

Let $s_j = \kappa_j^2 \mathrm{LRV}(H) / D_j$ and $S = \sum_i s_i$.

**Result.** The coupling $`G_{\mathrm{DC}} = \Omega_{jj} (\Omega^{-1})_{jj} = 1/(1 - R^2_{\mathrm{DC}})`$ is

```math
G_{\mathrm{DC}} = \frac{(1 + s_j)(1 + S - s_j)}{1 + S} .
```

**Derivation.** The long-run covariance of $X_j = \kappa_j H + e_j$ is $\Omega = \mathrm{LRV}(H) \kappa \kappa^\top + \mathrm{diag}(D)$. With $u_j^2 = s_j$ it equals $D^{1/2} (I + u u^\top) D^{1/2}$. The Sherman–Morrison formula gives $(I + u u^\top)^{-1} = I - u u^\top / (1 + S)$. So

```math
\Omega_{jj} = D_j (1 + s_j), \qquad (\Omega^{-1})_{jj} = \frac{1 + S - s_j}{D_j (1 + S)},
```

and their product is the result. If $s_i \to \infty$ for the other slice $i$, it tends to $1 + s_j$: the noisier slice sets the limit.

## 4. The backlog of the heavy slice

The heavy slice sends at the rate $r_{\mathrm{on}}$ during ON times (mean $T_{\mathrm{on}}$) and $r_{\mathrm{off}}$ otherwise. It is ON for a fraction $p$ of the time and has a buffer of $B$ bits. The small slices leave it the capacity $c$, with $r_{\mathrm{off}} < c < r_{\mathrm{on}}$.

**Result.** It is ON or backlogged for $k(c)$ times its ON time, with

```math
k(c) = 1 + \frac{r_{\mathrm{on}} - c}{c - r_{\mathrm{off}}}
\left( 1 - e^{-B / ((r_{\mathrm{on}} - c)\, T_{\mathrm{on}})} \right).
```

**Derivation.** Treat the traffic as a fluid and hold $c$ fixed. Assume that ON times are exponential, that each starts with an empty buffer, and that the buffer overflows only during ON times. Let $f$ be the fraction of time the slice is ON or backlogged. Then its output rate is $c$; otherwise it is $r_{\mathrm{off}}$. Over a long time, output equals input minus loss $\ell$:

```math
c f + r_{\mathrm{off}} (1 - f) = p\, r_{\mathrm{on}} + (1 - p)\, r_{\mathrm{off}} - \ell .
```

During an ON time the backlog grows at the rate $r_{\mathrm{on}} - c$ and fills the buffer after $T^{\ast} = B / (r_{\mathrm{on}} - c)$. An exponential ON time exceeds $T^{\ast}$ by $T_{\mathrm{on}} e^{-T^{\ast} / T_{\mathrm{on}}}$ on average, and ON times start at the rate $p / T_{\mathrm{on}}$. So

```math
\ell = p\, (r_{\mathrm{on}} - c)\, e^{-T^{\ast} / T_{\mathrm{on}}} .
```

Solving for $k = f / p$ gives the result.

## 5. The autocovariance of the scheduler state

**Model.** The capacity is $C_t = C_0 q(x_t)$, where $x$ is a Gaussian AR(1) process with standard deviation $\sigma$ and lag-one correlation $\phi$, and $q(x)$ is $1 + x$ limited to $[0.3, 1.7]$. Small slice $j$ is busy in a slot with probability $p_j = 1 - e^{-\lambda_j}$, independently between slots. The heavy slice, with weight $w_h$, is ON according to a two-state Markov chain $S_t$ with mean durations $T_{\mathrm{on}}$ and $T_{\mathrm{off}}$. When it is neither ON nor backlogged, it is busy with probability $p_0$, the chance of an arrival.

The one modelling step is the state of the heavy slice: its indicator of being ON or backlogged is set to $S_t k(x_t)$, where $k(x)$ is Section 4's factor at the capacity that the small slices leave, $c(x) = C_0 q(x) - \sum_j \lambda_j L_j$.

**Three uncorrelated parts.** Define

```math
g_0 = \frac{1}{q}, \qquad g_1 = k\, g_0, \qquad b = w_h (1 - p_0), \qquad
A = \sum_j w_j p_j + w_h p_0, \qquad \rho_s = 1 - \frac{1}{T_{\mathrm{on}}} - \frac{1}{T_{\mathrm{off}}},
```

where the sum runs over the small slices. Then

```math
C_0 h_t = \underbrace{A\, g_0(x_t) + b p\, g_1(x_t)}_{\text{capacity and backlog}}
+ \underbrace{b\, (S_t - p)\, g_1(x_t)}_{\text{bursts}}
+ \underbrace{\epsilon_t\, g_0(x_t)}_{\text{white}},
```

where $\epsilon_t$ collects the slot-to-slot randomness of which slices are busy. It has mean zero given $S$ and $x$, so the three parts are uncorrelated at every lag.

**Autocovariance.** Let $\alpha_m$ and $\beta_m$ be the coefficients of $A g_0 + b p g_1$ and of $g_1$ in normalised Hermite polynomials of $x / \sigma$. For a function $f$ with coefficients $a_m$, Mehler's formula gives

```math
\mathrm{Cov}\left( f(x_t), f(x_{t+u}) \right) = \sum_{m \ge 1} a_m^2\, \phi^{m |u|},
```

and the chain has the autocovariance $p (1-p) \rho_s^{|u|}$. Therefore $C_0 h_t$ has the autocovariance

```math
\gamma(u) = \sum_{m \ge 1} \alpha_m^2\, \phi^{m |u|} + v\, \mathbf{1}(u = 0)
+ b^2 p (1-p) \left[ (\mathrm{E} g_1)^2 \rho_s^{|u|} + \sum_{m \ge 1} \beta_m^2 (\rho_s \phi^m)^{|u|} \right],
```

where the variance of the white part is

```math
v = \mathrm{E}[g_0^2] \sum_j w_j^2 p_j (1 - p_j)
+ w_h^2 p_0 (1 - p_0) \left( \mathrm{E}[g_0^2] - p\, \mathrm{E}[k\, g_0^2] \right).
```

**Window averages.** Each term of $\gamma$ has the form $v' \rho^{|u|}$. The means of such a process over windows of $n$ slots have at lag $i$ the autocovariance

```math
\frac{v'}{n^2} \sum_{d = -(n-1)}^{n-1} (n - |d|)\, \rho^{|i n + d|},
```

and the long-run variance $\frac{v'}{n} \cdot \frac{1 + \rho}{1 - \rho}$. This gives the mean, the variance and the long-run variance of $H$, and with them $\varepsilon$ and $s_j$. The factor $C_0$ cancels from $G_{\mathrm{DC}}$.

**In the code** the series are cut at $m = 40$, and the last bracket of $v$ is $(1 - p \mathrm{E} k) \mathrm{E}[g_0^2]$. The white part is below 1% of the long-run variance of $H$ in every setting with capacity drift or bursts.

## 6. The information rate of a lasting shift

**Result.** Let $X$ be a causal and invertible Gaussian linear process with absolutely summable coefficients. A lasting shift $\Delta$ adds, per window and in the long run,

```math
I(\Delta) = \tfrac{1}{2}\, \Delta^\top \Omega^{-1} \Delta
```

to the Kullback–Leibler divergence between "shift" and "no shift". Slice $j$ alone adds $\Delta_j^2 / (2 \Omega_{jj})$, and filtering it with its own past does not change this.

**Derivation.** Write $X_t = \sum_{i \ge 0} \Psi_i \xi_{t-i}$ and, by invertibility, $\xi_t = X_t - \sum_{i \ge 1} \Pi_i X_{t-i}$, with independent $\xi_t \sim N(0, \Sigma)$ and $\Sigma$ positive definite. Let $\Psi = \sum_i \Psi_i$ and $\Pi = I - \sum_i \Pi_i$. Then $\Pi = \Psi^{-1}$, and summing the autocovariances gives

```math
\Omega = \Psi \Sigma \Psi^\top = \Pi^{-1} \Sigma\, \Pi^{-\top} .
```

Let $K_n$ be the divergence between the laws of $n$ windows with and without the shift.

*Lower bound.* The sample mean is a function of the data, so its divergence is at most $K_n$:

```math
\frac{K_n}{n} \ge \tfrac{1}{2}\, \Delta^\top \left( n\, \mathrm{Var}\, \bar X_n \right)^{-1} \Delta
\;\longrightarrow\; \tfrac{1}{2}\, \Delta^\top \Omega^{-1} \Delta .
```

*Upper bound.* Adding the fault-free past to the data cannot lower the divergence. Given this past, the data and the innovations $\xi_1, \dots, \xi_n$ determine each other. The shift moves $\xi_t$ by $c_t = (I - \sum_{1 \le i < t} \Pi_i) \Delta$ and changes nothing else. Hence

```math
K_n \le \sum_{t=1}^{n} \tfrac{1}{2}\, c_t^\top \Sigma^{-1} c_t .
```

Since $c_t \to \Pi \Delta$, the average of the right-hand side tends to $\frac{1}{2} (\Pi \Delta)^\top \Sigma^{-1} \Pi \Delta = I(\Delta)$.

*One slice.* The autocovariances of $X_{j,t}$ are absolutely summable, and its spectral density is positive because that of $X$ is positive definite. By the Wiener–Lévy theorem its logarithm also has absolutely summable Fourier coefficients. Their causal half, exponentiated, gives a causal and invertible representation with summable coefficients. So the first part applies to slice $j$ alone, with the long-run variance $\Omega_{jj}$.

*Whitening.* A filter with summable coefficients that sum to $M \ne 0$ turns the shift $\Delta_j$ into $M \Delta_j$ in the long run, and $\Omega_{jj}$ into $M^2 \Omega_{jj}$. The ratio $\Delta_j^2 / \Omega_{jj}$ is unchanged.

**The shift that gains nothing.** By the Cauchy–Schwarz inequality, $\Delta_j^2 \le \Omega_{jj} \Delta^\top \Omega^{-1} \Delta$, with equality exactly when $\Delta$ is proportional to column $j$ of $\Omega$, the pattern of the shared noise. Slice $j$ alone then has the full joint rate.

## 7. The gain at a finite false-alarm rate

Approximate a matched detector with rate $I$ by a CUSUM with independent Gaussian increments of the same rate. Siegmund's formulas (*Sequential Analysis*, Springer, 1985) then read

```math
\mathrm{ARL} = \frac{e^u - u - 1}{I}, \qquad \mathrm{delay} = \frac{u + e^{-u} - 1}{I},
```

where $u > 0$ grows with the threshold. Let $T_\Lambda(I)$ be the delay when the ARL is $\Lambda$.

**Result.** In this approximation, let $0 < I_1 < I_2$ be the rates of the single-slice and the joint detector. The gain $T_\Lambda(I_1) / T_\Lambda(I_2)$ lies strictly between 1 and $I_2 / I_1$. It increases with $\Lambda$ and tends to $I_2 / I_1$, but only logarithmically, because $T_\Lambda(I) = [\log(\Lambda I) - 1 + o(1)] / I$.

**Derivation.** Put $y = \Lambda I = e^u - u - 1$ and $\delta(y) = u + e^{-u} - 1$, so $T_\Lambda(I) = \delta(\Lambda I) / I$. Then $\delta'(y) = e^{-u} > 0$, and the elasticity of $\delta$ is

```math
\theta = \frac{y\, \delta'(y)}{\delta(y)} = \frac{1 - (1 + u) e^{-u}}{u - 1 + e^{-u}} .
```

Two facts hold for $u > 0$:

- $\theta < 1$. This is equivalent to $2 + u - (2 - u) e^u > 0$. The left side and its derivative vanish at $u = 0$, and its second derivative $u e^u$ is positive.
- $\theta$ decreases. Its derivative has the sign of $u^2 e^{-u} - (1 - e^{-u})^2$, which is negative because $u < 2 \sinh(u/2)$.

By the first fact $T_\Lambda(I)$ decreases in $I$, so the gain exceeds 1. The gain equals

```math
\frac{I_2}{I_1} \cdot \frac{\delta(\Lambda I_1)}{\delta(\Lambda I_2)},
```

which is below $I_2 / I_1$ because $\delta$ increases. The derivative of its logarithm with respect to $\log \Lambda$ is $\theta(\Lambda I_1) - \theta(\Lambda I_2)$, which is positive by the second fact. Finally, $u = \log y + o(1)$ gives $\delta(y) = \log y - 1 + o(1)$.

**How well it does.** For detectors matched to the fault, the measured gain was 0.52 to 1.65 times this prediction in the 30 eligible cases of notebook 12. It is less accurate at very small ARLs (notebook 13) and on Py5cheSim's recorded noise (notebook 25).

## 8. What regression adjustment keeps

Regression adjustment (Hawkins, *Technometrics* 33(1), 1991) replaces $X_j$ by $r_j = X_j - \sum_{i \ne j} b_{ij} X_i$.

**Result.** For a fault in slice $j$ alone and any fixed weights, the information rate of $r_j$ is at most the joint rate, with equality exactly for the regression weights computed from $\Omega$. With one reference slice $i$, the model of Section 2 and least-squares weights from single windows, the share of the joint rate that is kept is

```math
\eta_j = \frac{1 + s_j / (1 + s_i)}
{1 + s_j \left[ \dfrac{1}{(1 + v_i)^2} + \dfrac{1}{s_i} \left( \dfrac{v_i}{1 + v_i} \right)^2 \right]},
\qquad s_i = \frac{\kappa_i^2\, \mathrm{LRV}(H)}{D_i}, \quad v_i = \frac{\kappa_i^2\, \mathrm{Var}(H)}{D_i} .
```

**Derivation.** Write $r_j = b^\top X$ with $b_j = 1$. The fault shifts $r_j$ by $\Delta_j$, and the long-run variance of $r_j$ is $b^\top \Omega b$. By Section 6 its rate is $\Delta_j^2 / (2 b^\top \Omega b)$. Minimising $b^\top \Omega b$ subject to $b_j = 1$ gives column $j$ of $\Omega^{-1}$ divided by $`(\Omega^{-1})_{jj}`$, and the minimum $`1 / (\Omega^{-1})_{jj}`$. The rate is then $`\frac{1}{2} \Delta_j^2 (\Omega^{-1})_{jj}`$, the joint rate. The minimiser is unique, so every other choice has a lower rate.

For the second part, measure both delays in units of their response: $X_j / \kappa_j = H + e_j / \kappa_j$, and likewise for $i$. The least-squares weight from single windows is, in these units,

```math
a = \frac{\mathrm{Var}(H)}{\mathrm{Var}(H) + D_i / \kappa_i^2} = \frac{v_i}{1 + v_i} .
```

The residual $(1 - a) H + e_j / \kappa_j - a e_i / \kappa_i$ has the long-run variance

```math
\frac{D_j}{\kappa_j^2} \left[ 1 + s_j \left( (1 - a)^2 + \frac{a^2}{s_i} \right) \right],
```

because $\mathrm{LRV}(H) = s_j D_j / \kappa_j^2$ and $D_i / \kappa_i^2 = \mathrm{LRV}(H) / s_i$. Its minimum over $a$ is at $a = s_i / (1 + s_i)$ and equals $\frac{D_j}{\kappa_j^2} [1 + s_j / (1 + s_i)]$. The share $\eta_j$ is this minimum divided by the value at $a = v_i / (1 + v_i)$.

**What it means.** One weighted sum in the same window is enough when the reference slice shows the factor clearly in a single window (large $v_i$). When $v_i$ is small, the weight is too small and part of the slow noise remains. Notebook 33 compares the formula with simulation.

## 9. Where each formula is implemented and tested

| Section | Function in `slicead.theory` | Test in `tests/test_theory.py` or notebook |
|---|---|---|
| 2 | `own_noise` | `test_own_noise_with_a_varying_scheduler_state_follows_the_delta_method`, notebooks 18 and 19 |
| 3 | `gains_from_snr`, `coupling_gain` | `test_one_factor_gain_formula_matches_the_matrix_inverse`, notebooks 17–19 |
| 4 | `backlog_factor` | `test_backlog_factor_follows_flow_balance`, `test_flow_balance_gives_the_on_or_backlogged_fraction` |
| 5 | `slot_model`, `window_mean_autocov`, `h_statistics` | `test_window_mean_autocov_matches_a_direct_sum`, `test_h_statistics_match_the_simulator_in_the_default_scenario`, notebook 19 |
| 6 | `zero_frequency_gain`, `projected_rate` | `test_each_sample_of_a_var_adds_exactly_the_long_run_information`, `test_a_single_stream_carries_its_long_run_snr`, `test_filtering_moves_the_shift_and_the_long_run_covariance_together`, notebooks 10–12 |
| 7 | `matched_cusum_delay`, `finite_arl_gain` | `test_matched_cusum_delay_agrees_with_siegmund_at_the_calibrated_threshold`, `test_finite_arl_gain_lies_below_the_rate_ratio_and_rises_with_the_arl`, notebooks 12 and 13 |
| 8 | `regression_share`, `one_factor_regression_share` | `test_the_coupling_and_the_regression_share_match_matrix_algebra`, `test_regression_keeps_everything_only_with_long_run_weights`, notebook 33 |
