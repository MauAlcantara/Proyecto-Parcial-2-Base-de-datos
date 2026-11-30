"""
Red Neuronal Artificial (MLP) con Backpropagation explícito en NumPy.

Características:
- Inicialización He para capas ocultas con activación ReLU.
- Soporte para clasificación binaria (Sigmoid + Binary Cross-Entropy) y
  multiclase (Softmax + Categorical Cross-Entropy).
- Optimizador Adam con mini-lotes (mini-batch gradient descent).
- Regularización L2 (weight decay) y pesos de clase opcionales.
- Entrenamiento garantizado por >= 50 épocas con registro exacto de
  train_loss y val_loss en cada época.
- Restauración automática de los mejores pesos (mínimo val_loss) y
  detección analítica de la época exacta de inicio de divergencia / sobreajuste.
"""

from __future__ import annotations
import numpy as np


class BackpropMLP:
    """Perceptrón Multicapa con Backpropagation explícito y optimizador Adam."""

    def __init__(
        self,
        hidden_layers: tuple[int, ...] = (128, 64, 32),
        n_classes: int = 2,
        learning_rate: float = 1e-3,
        l2_reg: float = 1e-4,
        batch_size: int = 1024,
        epochs: int = 60,
        class_weights: np.ndarray | None = None,
        random_state: int = 42,
    ):
        if epochs < 50:
            raise ValueError("El criterio de convergencia exige al menos 50 épocas.")
        self.hidden_layers = hidden_layers
        self.n_classes = n_classes
        self.is_binary = (n_classes == 2)
        self.lr = learning_rate
        self.l2_reg = l2_reg
        self.batch_size = batch_size
        self.epochs = epochs
        self.class_weights = class_weights
        self.random_state = random_state

        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.best_weights: list[np.ndarray] = []
        self.best_biases: list[np.ndarray] = []
        self.history: dict[str, list[float]] = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
        }
        self.best_epoch: int = 1
        self.best_val_loss: float = float("inf")
        self.divergence_epoch: int | None = None

    def _init_params(self, input_dim: int) -> None:
        rng = np.random.default_rng(self.random_state)
        out_dim = 1 if self.is_binary else self.n_classes
        dims = [input_dim, *self.hidden_layers, out_dim]
        self.weights = []
        self.biases = []
        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i + 1]
            # Inicialización He para capas ReLU, Xavier para capa de salida
            scale = np.sqrt(2.0 / fan_in) if i < len(dims) - 2 else np.sqrt(1.0 / fan_in)
            W = (rng.standard_normal((fan_in, fan_out)) * scale).astype(np.float32)
            b = np.zeros((1, fan_out), dtype=np.float32)
            self.weights.append(W)
            self.biases.append(b)

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clip = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z_clip))

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(np.clip(z_shift, -30.0, 30.0))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        activations = [X]
        pre_activations = []
        A = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            Z = A @ self.weights[i] + self.biases[i]
            pre_activations.append(Z)
            if i < n_layers - 1:
                A = np.maximum(0.0, Z)  # ReLU
            else:
                A = self._sigmoid(Z) if self.is_binary else self._softmax(Z)
            activations.append(A)
        return activations, pre_activations

    def _compute_loss(self, probs: np.ndarray, y: np.ndarray) -> float:
        eps = 1e-7
        n = len(y)
        if self.is_binary:
            p = np.clip(probs.ravel(), eps, 1.0 - eps)
            loss_vec = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        else:
            p = np.clip(probs[np.arange(n), y.astype(np.int64)], eps, 1.0)
            loss_vec = -np.log(p)
        if self.class_weights is not None:
            sample_w = self.class_weights[y.astype(np.int64)]
            data_loss = float(np.sum(loss_vec * sample_w) / np.sum(sample_w))
        else:
            data_loss = float(np.mean(loss_vec))
        return data_loss

    def _evaluate_loss(self, X: np.ndarray, y: np.ndarray, chunk_size: int = 8192) -> float:
        """Calcula pérdida en bloques para evitar picos de memoria en conjuntos grandes."""
        total_loss = 0.0
        total_weight = 0.0
        n = X.shape[0]
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            Xb = X[start:end]
            yb = y[start:end]
            acts, _ = self._forward(Xb)
            probs = acts[-1]
            eps = 1e-7
            if self.is_binary:
                p = np.clip(probs.ravel(), eps, 1.0 - eps)
                lv = -(yb * np.log(p) + (1.0 - yb) * np.log(1.0 - p))
            else:
                p = np.clip(probs[np.arange(len(yb)), yb.astype(np.int64)], eps, 1.0)
                lv = -np.log(p)
            if self.class_weights is not None:
                sw = self.class_weights[yb.astype(np.int64)]
                total_loss += float(np.sum(lv * sw))
                total_weight += float(np.sum(sw))
            else:
                total_loss += float(np.sum(lv))
                total_weight += float(len(yb))
        return total_loss / max(total_weight, 1e-12)

    def _detect_divergence_epoch(self) -> int:
        """
        Detecta la época exacta donde val_loss comienza a divergir respecto a train_loss
        (sobreajuste sostenido: val_loss supera el óptimo mientras train_loss sigue bajando).
        """
        val_losses = self.history["val_loss"]
        train_losses = self.history["train_loss"]
        best_idx = int(np.argmin(val_losses))  # 0-based
        best_val = val_losses[best_idx]

        # Buscar la primera época posterior al óptimo donde val_loss sube de forma sostenida
        # (>= 3 épocas consecutivas por encima del mínimo) mientras train_loss desciende.
        for idx in range(best_idx + 1, len(val_losses)):
            window_end = min(idx + 3, len(val_losses))
            val_rising = all(val_losses[k] > best_val for k in range(idx, window_end))
            train_falling = train_losses[idx] < train_losses[best_idx]
            if val_rising and train_falling:
                return idx + 1  # 1-based epoch

        # Si el óptimo ocurrió cerca del final, devolver la época inmediata posterior si existe
        return min(best_idx + 2, len(val_losses))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        verbose: bool = True,
    ) -> "BackpropMLP":
        X_tr = np.asarray(X_train, dtype=np.float32)
        y_tr = np.asarray(y_train, dtype=np.float32 if self.is_binary else np.int64)
        X_v = np.asarray(X_val, dtype=np.float32)
        y_v = np.asarray(y_val, dtype=np.float32 if self.is_binary else np.int64)

        self._init_params(X_tr.shape[1])
        n_layers = len(self.weights)

        # Estados del optimizador Adam
        m_W = [np.zeros_like(W) for W in self.weights]
        v_W = [np.zeros_like(W) for W in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
        step = 0

        rng = np.random.default_rng(self.random_state)
        n_samples = X_tr.shape[0]
        self.history = {"epoch": [], "train_loss": [], "val_loss": []}
        self.best_val_loss = float("inf")
        self.best_epoch = 1

        for epoch in range(1, self.epochs + 1):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                Xb = X_tr[idx]
                yb = y_tr[idx]
                bs = Xb.shape[0]

                # 1. Propagación hacia adelante (Forward Pass)
                acts, pre_acts = self._forward(Xb)
                probs = acts[-1]

                # 2. Retropropagación del error (Backpropagation)
                if self.is_binary:
                    dZ = probs - yb.reshape(-1, 1)
                else:
                    dZ = probs.copy()
                    dZ[np.arange(bs), yb] -= 1.0

                if self.class_weights is not None:
                    sw = self.class_weights[yb.astype(np.int64)].reshape(-1, 1).astype(np.float32)
                    dZ *= sw
                    denom = float(np.sum(sw))
                else:
                    denom = float(bs)

                dZ /= max(denom, 1e-12)

                step += 1
                bc1 = 1.0 - (beta1 ** step)
                bc2 = 1.0 - (beta2 ** step)

                for i in range(n_layers - 1, -1, -1):
                    dW = acts[i].T @ dZ + self.l2_reg * self.weights[i]
                    db = np.sum(dZ, axis=0, keepdims=True)

                    if i > 0:
                        dA_prev = dZ @ self.weights[i].T
                        dZ = dA_prev * (pre_acts[i - 1] > 0.0).astype(np.float32)

                    # 3. Actualización Adam
                    m_W[i] = beta1 * m_W[i] + (1.0 - beta1) * dW
                    v_W[i] = beta2 * v_W[i] + (1.0 - beta2) * (dW * dW)
                    m_b[i] = beta1 * m_b[i] + (1.0 - beta1) * db
                    v_b[i] = beta2 * v_b[i] + (1.0 - beta2) * (db * db)

                    m_W_hat = m_W[i] / bc1
                    v_W_hat = v_W[i] / bc2
                    m_b_hat = m_b[i] / bc1
                    v_b_hat = v_b[i] / bc2

                    self.weights[i] -= self.lr * m_W_hat / (np.sqrt(v_W_hat) + eps_adam)
                    self.biases[i] -= self.lr * m_b_hat / (np.sqrt(v_b_hat) + eps_adam)

            # Evaluación exacta de pérdida al final de cada época
            tr_loss = self._evaluate_loss(X_tr, y_tr)
            va_loss = self._evaluate_loss(X_v, y_v)
            self.history["epoch"].append(epoch)
            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(va_loss)

            if va_loss < self.best_val_loss:
                self.best_val_loss = va_loss
                self.best_epoch = epoch
                self.best_weights = [W.copy() for W in self.weights]
                self.best_biases = [b.copy() for b in self.biases]

            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == self.epochs):
                print(
                    f"    [BackpropMLP] Época {epoch:02d}/{self.epochs} | "
                    f"train_loss={tr_loss:.5f} | val_loss={va_loss:.5f}"
                )

        self.divergence_epoch = self._detect_divergence_epoch()
        # Restaurar pesos del punto óptimo de validación para inferencia
        self.weights = [W.copy() for W in self.best_weights]
        self.biases = [b.copy() for b in self.best_biases]
        return self

    def predict_proba(self, X: np.ndarray, chunk_size: int = 8192) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        outs = []
        for start in range(0, X_arr.shape[0], chunk_size):
            acts, _ = self._forward(X_arr[start : start + chunk_size])
            outs.append(acts[-1])
        probs = np.vstack(outs)
        if self.is_binary:
            p1 = probs.ravel()
            return np.column_stack([1.0 - p1, p1])
        return probs

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        probs = self.predict_proba(X)
        if self.is_binary:
            return (probs[:, 1] >= threshold).astype(np.int64)
        return np.argmax(probs, axis=1).astype(np.int64)
