# JRT v3 · Heat diffusion answer key

**22 December 2026**

## 01 What counts as understanding?

**Physics lab  /  Instructor key**

The supplied workflow specifies a model and integration checks. This activity adds an independent check of scientific correctness. It is designed for a student familiar with elementary algebra, logarithms and the physical setup.

### Answer key

| Task | Expected reasoning |
|---|---|
| Estimate | $\Delta t=0.5$ and $r=0.61049803$. The result is $\alpha\approx0.1000$. |
| Predict | The held-out midpoint at $t=0.75$ is approximately 0.47700880. |
| Challenge | With $\alpha=0.2$ the midpoint at $t=0.5$ is about 0.37270784. The absolute discrepancy is about 0.23779. A successful run can give the wrong physical answer. |
| Remove evidence | At time zero the exponential is one for every $\alpha$. At the endpoints the sine vanishes. These observations cannot distinguish any of the candidate coefficients. |
| Count | The 256 generated coordinates add zero sensor measurements. One coefficient belongs to this one fitted system. |

### What students would need from JRT

A lab maintainer should provide a tested environment, one prepared problem and a small input form for measurements, times, coordinates and units. Show the reference calculation, the fitted curve, held-out residuals and the number of observations. Expose whether a parameter was fixed or estimated. Keep collocation points visually distinct from sensor readings.

**Readiness test.** A new student should be able to reproduce the reference, change the input source, explain the units, and reject the intentionally wrong coefficient without an ML expert guiding each step. Test that with real students before calling the interface beginner-ready.

**Limits.** This shortcut relies on the specified single-mode, noiseless model. With $x=X/L$ and $t=t_{\mathrm{phys}}/T$, dimensional diffusivity is $\alpha_{\mathrm{phys}}=\alpha L^2/T$. Real measurements need appropriate boundary conditions, calibration, uncertainty analysis and an independently validated baseline. Do not treat the fitted dimensionless number as a value in square metres per second.

*Related material · Review E06, HEAT-06 and RUN-06. This is an optional exercise, separate from the acceptance suite.*

