# JRT v3 · Heat diffusion worksheet

**22 December 2026**

## 01 Can you trust a fitted diffusivity?

**Physics lab  /  Student worksheet**

**Goal.** Estimate one diffusion coefficient without training a model. Then use the result to check a hypothetical model report. You need a calculator with a natural logarithm and an exponential function. You do not need a JRT installation.

### The physical setup

Consider a rod of unit length with its ends held at zero. Use dimensionless position $x$, time $t$ and a normalised temperature difference $u$. Assume constant positive diffusivity $\alpha$, no heat sources and initial profile $\sin(\pi x)$. The model and its exact solution are

$$
u_t=\alpha u_{xx},\qquad u(x,t)=\sin(\pi x)\exp(-\alpha\pi^2t).
$$

At the midpoint, $\sin(\pi/2)=1$. The following two readings come from the same rod. Treat them as noiseless apart from rounding.

| Position | Time | Temperature difference |
|---|---|---|
| 0.5 | 0 | 1.00000000 |
| 0.5 | 0.5 | 0.61049803 |

### Your tasks

**1. Estimate.** Divide the second value by the first. Call the result $r$. Take natural logarithms to recover $\alpha=-\log(r)/(\pi^2\Delta t)$. Write down the time difference you used.

**2. Predict.** Use your estimate to predict the midpoint value at $t=0.75$. Give this prediction to the instructor before seeing the held-out reading.

**3. Challenge a result.** A fitting program reports a positive coefficient of 0.2 and a successful run. Calculate its prediction for $t=0.5$. Does it agree with the measured value? What would you tell a lab partner?

**4. Remove evidence.** Suppose you can see only the initial profile and temperatures at the two ends. Could you distinguish any two positive coefficients under these assumptions? Explain why.

**5. Count.** The program evaluates its field at 256 generated points. How many new sensor readings did it obtain? How many independent coefficient estimates should the report count for this one fit?

*Related material · Adapted from the JRT v3 mathematical companion, pages 28-29. All data are synthetic.*

