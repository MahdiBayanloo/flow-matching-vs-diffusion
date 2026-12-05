"""
flow_matching.py -- Flow matching: loss and ODE sampler.

THE IDEA (course notebook 09, extended to any dimension)
--------------------------------------------------------
We want to transform easy-to-sample noise X0 ~ N(0, I) into data X1 ~ p_data.

Draw a straight line between a noise sample and a data sample:
    X_t = (1 - t) X0 + t X1,          t in [0, 1].
As t goes 0 -> 1, the distribution of X_t deforms from Gaussian to data.

A point moving along this line has constant velocity
    d X_t / dt = X1 - X0.
Flow matching trains a network u_theta(x, t) to predict this velocity:

    L(theta) = E_{t ~ U[0,1], X0 ~ N(0,I), X1 ~ p_data}
                 || u_theta(X_t, t) - (X1 - X0) ||^2 .

The theory (continuity equation) guarantees: the minimizer of L is the
CONDITIONAL EXPECTATION  u*(x,t) = E[X1 - X0 | X_t = x], and integrating the
ODE  dY/dt = u*(Y, t)  from Y0 ~ N(0,I) yields Y1 distributed as p_data.

Sampling = solving that ODE numerically (we use Heun / RK2 steps; the number
of steps is a knob we study in the experiments).
"""

import torch


def flow_matching_loss(model, x1):
    """One minibatch of the FM objective.

    x1     : (B, ...) batch of real data.
    Returns scalar loss.
    """
    b = x1.shape[0]
    x0 = torch.randn_like(x1)                         # noise endpoints
    t = torch.rand(b, device=x1.device)               # per-sample times
    # broadcast t over all non-batch dims
    t_ = t.reshape(b, *([1] * (x1.dim() - 1)))
    xt = (1.0 - t_) * x0 + t_ * x1                    # point on the line
    target = x1 - x0                                  # true (conditional) velocity
    pred = model(xt, t)
    return ((pred - target) ** 2).mean()


@torch.no_grad()
def sample_ode(model, n_samples, shape, n_steps=100, device="cpu", *, callback=None):
    """Generate samples by integrating dY/dt = u_theta(Y, t) from t=0 to 1.

    Heun's method (2nd-order Runge-Kutta): predict with an Euler step, then
    average the slopes at both ends. Much more accurate than plain Euler for
    the same number of network evaluations per unit accuracy.

    shape : shape of ONE sample, e.g. (2,) or (1, 28, 28).
    """
    if n_steps < 1 or n_samples < 1:
        raise ValueError("positive n_steps and n_samples required")
    model.eval()
    y = torch.randn(n_samples, *shape, device=device)  # Y0 ~ N(0, I)
    if callback is not None:
        callback(0, y.detach().clone())
    dt = 1.0 / n_steps
    for k in range(n_steps):
        t = torch.full((n_samples,), k * dt, device=device)
        v1 = model(y, t)
        y_euler = y + dt * v1                          # predictor
        v2 = model(y_euler, t + dt)                    # slope at endpoint
        y = y + dt * 0.5 * (v1 + v2)                   # corrector (Heun)
        if callback is not None:
            callback(k + 1, y.detach().clone())
    return y
