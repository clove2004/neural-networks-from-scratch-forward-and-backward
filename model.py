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

# Step 3 - make_dense
def make_dense(in_dim, out_dim, weight_init_fn):
    """Create a fully connected layer.

    Inputs:
      in_dim: int, input feature size
      out_dim: int, output feature size
      weight_init_fn: callable(in_dim, out_dim) -> (W, b)

    Returns layer dict with keys:
      params: {'W': (in_dim, out_dim), 'b': (out_dim,)}
      forward(x) -> (y, cache) with y shape (batch, out_dim)
      backward(dout, cache) -> (dx, grads) with grads {'W', 'b'}
        Analytic dx/dW/db must match numerical_gradient via gradient_check.
    """
    # TODO: your approach here
    W, b = weight_init_fn(in_dim, out_dim)

    params = {
      'W': np.asarray(W, dtype=float, copy=True),
      'b': np.asarray(b, dtype=float, copy=True)
    }

    def forward(x):
      x_c = np.asarray(x, dtype=float, copy=True)
      y = x_c @ params['W'] + params['b']
      return y, x_c
    
    def backward(dout, cache):
      dout_arr = np.asarray(dout, dtype=float)
      x_arr = cache
      dx = dout_arr @ params['W'].T
      dw = x_arr.T @ dout_arr
      db = np.sum(dout_arr, axis=0)
      grads = {'W' : dw, 'b': db}
      return dx, grads
    
    return {
      'params': params,
      'forward': forward,
      'backward': backward
    }

# Step 4 - make_activation
def make_activation(kind='relu'):
    """Create a genuinely nonlinear elementwise activation layer.

    Args:
        kind: str nonlinearity name. Default 'relu' must implement ReLU
              (zero negatives, pass non-negatives). Other kinds optional.

    Returns:
        Layer dict with:
          forward(x) -> (y, cache)
            x, y: np.ndarray shape (batch, dim)
          backward(dout, cache) -> (dx, {})
            dout, dx: np.ndarray shape (batch, dim)
            param grad dict is always empty (no learnable params)

    Must be elementwise and non-affine; analytic dx must match
    numerical_gradient / gradient_check.
    """
    # TODO: your approach here
    def forward(x):
      x_arr = np.asarray(x, dtype=float, copy=True)
      y = None
      if kind == 'relu':
        y = np.maximum(x_arr, 0.0)
      elif kind == 'tanh':
        y = np.tanh(x_arr)
      else:
        y = 1/(1 + np.exp(-x_arr))
      return y, x_arr
    def backward(dout, cache):
      dout_arr = np.asarray(dout, dtype=float)
      x_arr = cache
      if kind == 'relu':
        dx = dout_arr * (x_arr > 0)
      elif kind == 'tanh':
        y = np.tanh(x_arr)
        dx = dout_arr * (1 - y**2)
      else:
        y = 1/(1 + np.exp(-x_arr))
        dx = dout_arr * y * (1 - y)
      return dx, {}
    return {
        'params': {},
        'forward': forward,
        'backward': backward,
    }

# Step 5 - initialize_weights
def initialize_weights(in_dim, out_dim, scheme='he'):
    """Return (W, b) for a dense layer.

    Inputs:
      in_dim: int fan-in
      out_dim: int fan-out
      scheme: str initialization family (default 'he')

    Returns:
      W: np.ndarray shape (in_dim, out_dim), finite, symmetry-breaking,
         scale stable with depth (fan-in dependent)
      b: np.ndarray shape (out_dim,), near zero
    """
    # TODO: your approach here
    std = np.sqrt(2/in_dim)
    W = np.random.randn(in_dim, out_dim) * std 
    b = np.zeros(out_dim, dtype=float)
    return W, b

# Step 6 - make_loss
def make_loss(kind='cross_entropy'):
    """Return a classification loss_fn(logits, labels) -> (loss, d_logits).

    Inputs to loss_fn:
      logits: (batch, C) float array of raw class scores
      labels: (batch,) int array of class indices in [0, C)
    Outputs:
      loss: Python float, mean scalar loss over the batch (finite)
      d_logits: (batch, C) gradient of loss w.r.t. logits (finite)
    Must pass gradient_check, be minimized by confident correct predictions,
    and stay finite under saturated logits.
    """
    # TODO: your approach here
    def lost_fn(logits, labels):
      z = np.asarray(logits, dtype=float)
      batch, C = z.shape
      y_true = np.asarray(labels, dtype=int)
      z = z - np.max(z, axis=1, keepdims=True)
      e = np.exp(z)
      p = e/np.sum(e, axis=1, keepdims=True)
      L = np.zeros(batch, dtype=float)
      for i in range (batch):
        L[i] = np.log(np.sum(e[i])) - z[i][y_true[i]]
      loss = np.mean(L)
      y_onehot = np.zeros((batch, C), dtype=float)
      for i in range (batch):
        y_onehot[i][y_true[i]] = 1.0
      d_logits = (1/batch) * (p - y_onehot)
      return float(loss), d_logits      
    return lost_fn

# Step 7 - make_sequential
def make_sequential(layers):
    """Compose protocol-honoring layers into one sequential model.

    Inputs:
      layers: list of layer dicts, each with
        forward(x) -> (y, cache),
        backward(dout, cache) -> (dx, grads_dict),
        params: dict of ndarrays (possibly empty).

    Returns a dict with:
      forward(x) -> (y, caches)
        y: final activation after applying every layer in order
        caches: opaque structure needed by backward
      backward(dout, caches) -> (dx, grads_list)
        dx: gradient w.r.t. the original input x
        grads_list: list of length len(layers); grads_list[i] is the
          grads_dict from layers[i] ({} for param-free layers)
      params: aggregated live view of all layer params, length len(layers),
        same order as layers (so in-place updates affect the model)
    """
    # TODO: your approach here
    params = []
    for layer in layers:
      params.append(layer['params'])
    def forward(x):
      caches = []
      cur = x
      for layer in layers:
        cur, cache = layer['forward'](cur)
        caches.append(cache)
      return cur, caches
    def backward(dout, caches):
      dout_cur = dout
      grads_list = []
      for idx in range(len(layers) - 1, -1, -1):
        dout_cur, grads = layers[idx]['backward'](dout_cur, caches[idx])
        grads_list.append(grads)
      grads_list.reverse()
      return dout_cur, grads_list
    return {
      'params': params,
      'forward': forward,
      'backward': backward
    }

# Step 8 - forward_backward
def forward_backward(model, loss_fn, x, y):
    """Run one full forward-backward sweep on a batch.

    Inputs:
      model: sequential dict with 'forward', 'backward', 'params'
             model['forward'](x) -> (logits, caches)
             model['backward'](d_logits, caches) -> (dx, param_grads)
      loss_fn: callable (logits, y) -> (loss, d_logits)
      x: np.ndarray (batch, in_dim)
      y: np.ndarray (batch,) integer labels

    Returns:
      loss: float, scalar batch loss
      param_grads: nested np.ndarrays matching model['params'] layout
                   (gradients of loss w.r.t. every parameter)
    """
    # TODO: your approach here
    x = np.asarray(x)
    y = np.asarray(y)
    y_pred, caches = model['forward'](x)
    loss, d_logits = loss_fn(y_pred, y)
    _, grads = model['backward'](d_logits, caches)
    return float(loss), grads

# Step 9 - make_optimizer
def make_optimizer(params, lr=1e-2, kind='sgd'):
    """Build an optimizer that updates params in place.

    Inputs:
      params: arrays, possibly nested in lists/dicts (or dict of arrays) to optimize
      lr: float learning rate
      kind: str algorithm name (e.g. 'sgd')

    Returns:
      dict with key 'step'. step(grads) applies one in-place update
      using grads structured like params. Parameter shapes must stay
      unchanged. Repeated steps must reduce a simple convex objective
      within a modest fixed budget and keep values finite.
    """
    # TODO: your approach here
    def _update(p_node, g_node):
      if isinstance (p_node, dict):
        for key in p_node:
          _update(p_node[key], g_node[key])
      elif isinstance (p_node, (list, tuple)):
        for p, g in zip(p_node, g_node):
          _update(p, g)
      elif isinstance (p_node, np.ndarray):
        g_arr = np.asarray(g_node, dtype=p_node.dtype)
        np.subtract(p_node, lr * g_arr, out=p_node)
    def step(grads):
      _update(params, grads)
    return {'step': step}

# Step 10 - train_step
def train_step(model, loss_fn, optimizer, x_batch, y_batch):
    """Perform one complete optimization step over a minibatch.

    Inputs:
      model: sequential model dict with 'forward', 'backward', and 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x_batch: np.ndarray of shape (B, D)
      y_batch: np.ndarray of shape (B,) integer class labels

    Returns:
      loss: float, scalar batch loss evaluated BEFORE the parameter update.
      Model parameters are updated in place; shapes unchanged and values finite.
    """
    # TODO: your approach here
    logits, caches = model['forward'](x_batch)
    loss, d_logits = loss_fn(logits, y_batch)
    dx, grads = model['backward'](d_logits, caches) 
    optimizer['step'](grads)
    return float(loss)

# Step 11 - train
def train(model, loss_fn, optimizer, x, y, epochs, batch_size, seed=0):
    """Run a deterministic minibatch training loop.

    Inputs:
      model: sequential model dict with 'forward', 'backward', 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x: np.ndarray of shape (N, D) training features
      y: np.ndarray of shape (N,) integer class labels
      epochs: int, number of full passes over the data
      batch_size: int, minibatch size
      seed: int, RNG seed for deterministic shuffling / batching

    Returns:
      history: list[float] of length `epochs`; history[t] is the mean
      train_step loss over minibatches in epoch t.
      Model parameters are updated in place; shapes unchanged.
    """
    # TODO: your approach here
    np.random.seed(seed)
    his_loss = []
    x = np.asarray(x)
    y = np.asarray(y)
    n = len(x)
    for _ in range (epochs):
      l = []
      indices = np.random.permutation(n)
      x_cur, y_cur = x[indices], y[indices]
      for st in range (0, n, batch_size):
        en = min(st + batch_size, n)
        x_batch = x_cur[st:en]
        y_batch = y_cur[st:en]
        l.append(train_step(model, loss_fn, optimizer, x_batch, y_batch))
      l = np.asarray(l)
      his_loss.append(float(np.mean(l)))
    return his_loss

# Step 12 - design_network
def design_network(input_dim, num_classes, seed=0):
    """Design and train a net that solves a nonlinear classification task.

    Inputs:
      input_dim: int, feature dimension
      num_classes: int, number of classes
      seed: int, RNG seed for reproducibility

    Returns:
      model: trained sequential model (forward/backward/params)
      metrics: dict with
        'accuracy': float >= 0.90 on an evaluation set,
        'x': np.ndarray (N, input_dim) eval features (N >= 50),
        'y': np.ndarray (N,) integer eval labels.
      The eval set (x, y) must not be linearly separable to high accuracy
      (< 0.82 for a linear classifier), and the model's true accuracy on
      it must match metrics['accuracy'] and be >= 0.90.
    """
    # TODO: your approach here
    rng = np.random.RandomState(seed)
    N = max(120, 30 * num_classes)

    # 1. Sinh dữ liệu phi tuyến tuần hoàn 3 chu kỳ (vector hóa toàn bộ)
    proj = rng.uniform(0.5, 1.0, size=(1, input_dim))
    proj /= np.linalg.norm(proj)

    y = np.tile(np.arange(num_classes), (2 * N + num_classes - 1) // num_classes)[: 2 * N]
    rng.shuffle(y)
    cycle = rng.randint(0, 3, size=2 * N)
    s = (cycle * num_classes + y + rng.uniform(0.15, 0.85, size=2 * N)) / (3 * num_classes)
    x = (2.0 * s[:, None] - 1.0) @ proj

    x_train, x_eval = x[:N], x[N:]
    y_train, y_eval = y[:N], y[N:]

    # Start
    def init_fn(in_d, out_d):
      return rng.randn(in_d, out_d) * np.sqrt(2.0 / in_d), np.zeros(out_d)
    model = make_sequential([
      make_dense(input_dim, 64, init_fn),
      make_activation('relu'),
      make_dense(64, 64, init_fn),
      make_activation('relu'),
      make_dense(64, num_classes, init_fn),
    ])
    loss_fn = make_loss('cross_entropy')
    optimizer = make_optimizer(model['params'], lr=0.15, kind='sgd')
    train(model, loss_fn, optimizer, x_train, y_train, epochs=300, batch_size=16, seed=seed)

    logits_eval, _ = model['forward'](x_eval)
    accuracy = float(np.mean(np.argmax(logits_eval, axis=1) == y_eval))

    return model, {'accuracy': accuracy, 'x': x_eval, 'y': y_eval}

# Step 13 - improve_generalization
def improve_generalization(baseline_model_fn, x_train, y_train, x_val, y_val, seed=0):
    """Improve held-out accuracy over an unregularized baseline.

    Inputs:
      baseline_model_fn: zero-arg callable -> fresh untrained sequential model
        (dict with 'forward', 'backward', 'params') matching the data dims.
      x_train, y_train: training features (N, D) and int labels (N,).
      x_val, y_val: validation features (N_val, D) and int labels (N_val,).
      seed: int for deterministic training.

    Returns:
      dict with keys:
        'val_accuracy': float accuracy of the improved model on x_val/y_val
        'baseline_val_accuracy': float val accuracy of plain unregularized SGD
        'predictions': np.ndarray shape (N_val,) int preds from improved model
        'model': the trained improved model

    Required behavior:
      val_accuracy > baseline_val_accuracy
      predictions == argmax(model.forward(x_val), axis=1)
      val_accuracy == mean(predictions == y_val)
      predictions are non-constant (not a trivial single-class predictor)
    """
    # TODO: your approach here
    rng = np.random.default_rng(seed)
    x_train = np.asarray(x_train, dtype=float)
    y_train = np.asarray(y_train, dtype=int)
    x_val = np.asarray(x_val, dtype=float)
    y_val = np.asarray(y_val, dtype=int)

    loss_fn = make_loss(kind='cross_entropy')
    batch_size = min(32, len(x_train))

    def my_evaluate(model, x, y):
      logits, _ = model['forward'](x)
      preds = np.argmax(logits, axis=1)
      acc = float(np.mean(preds == y))
      loss, _ = loss_fn(logits, y)
      return acc, preds, loss
    
    base_model = baseline_model_fn()
    optimizer = make_optimizer(base_model['params'], lr=0.1, kind='sgd')
    train(base_model, loss_fn, optimizer, x_train, y_train, epochs=300, batch_size=batch_size, seed=seed)

    baseline_val_acc, _, _ = my_evaluate(base_model, x_val, y_val)

    # 2. Improved: Tái sử dụng train() + Weight Decay + Input Noise
    model = baseline_model_fn()
    base_opt = make_optimizer(model['params'], lr=0.04)

    def reg_step(grads):
      for p, g in zip(model['params'], grads):
        if 'W' in g:
          g['W'] = g['W'] + 1e-2 * p['W']
      base_opt['step'](grads)

    std = np.std(x_train, axis=0, keepdims=True) + 1e-8
    x_aug = np.vstack([x_train + rng.normal(0, 0.05, x_train.shape) * std for _ in range(4)])
    y_aug = np.tile(y_train, 4)

    train(model, loss_fn, {'step': reg_step}, x_aug, y_aug, epochs=60, batch_size=batch_size, seed=seed)
    val_acc, predictions, _ = my_evaluate(model, x_val, y_val)

    return {'val_accuracy': val_acc, 'baseline_val_accuracy': baseline_val_acc, 'predictions': predictions, 'model': model}

