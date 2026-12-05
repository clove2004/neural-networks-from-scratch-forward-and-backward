"""
Neural Networks From Scratch: Forward and Backward

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - numerical_gradient
def numerical_gradient(f, x, eps=1e-5):
    # TODO: Estimate the gradient of scalar f w.r.t. array x via central finite differences
    x_work = np.array(x, dtype=np.float64, copy=True)
    grad = np.zeros_like(x_work, dtype=np.float64)

    for idx in np.ndindex(x_work.shape):
        orig = x_work[idx]

        x_work[idx] = orig + eps
        f_add = f(x_work)

        x_work[idx] = orig - eps
        f_minus = f(x_work)

        x_work[idx] = orig
        grad[idx] = (f_add - f_minus)/(eps*2)
    return grad

# Step 2 - gradient_check
def gradient_check(analytic_grad, numeric_grad, tol=1e-5):
    # TODO: Return max relative error between analytic and numeric gradients.
    ans = -np.inf
    for idx in np.ndindex(analytic_grad.shape):
        Re = np.abs(analytic_grad[idx] - numeric_grad[idx])/max(np.abs(analytic_grad[idx]), np.abs(numeric_grad[idx]), tol)
        ans = max(ans, Re)
    return ans

# Step 3 - make_dense (not yet solved)
# TODO: implement

# Step 4 - make_activation (not yet solved)
# TODO: implement

# Step 5 - initialize_weights (not yet solved)
# TODO: implement

# Step 6 - make_loss (not yet solved)
# TODO: implement

# Step 7 - make_sequential (not yet solved)
# TODO: implement

# Step 8 - forward_backward (not yet solved)
# TODO: implement

# Step 9 - make_optimizer (not yet solved)
# TODO: implement

# Step 10 - train_step (not yet solved)
# TODO: implement

# Step 11 - train (not yet solved)
# TODO: implement

# Step 12 - design_network (not yet solved)
# TODO: implement

# Step 13 - improve_generalization (not yet solved)
# TODO: implement

