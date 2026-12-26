"""Small supervised estimators with explicit gradients."""
import numpy as np


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


class LinearModel:
    def __init__(self, binary=False, rate=0.1, steps=600):
        self.binary, self.rate, self.steps = binary, rate, steps

    def fit(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.ndim != 2 or y.shape != (len(x),) or not len(x):
            raise ValueError("Expected a nonempty feature matrix and target vector")
        if self.binary and not np.isin(y, [0, 1]).all():
            raise ValueError("Binary targets must be 0 or 1")
        self.mean = x.mean(0)
        self.scale = np.where(x.std(0) > 0, x.std(0), 1.)
        z = (x - self.mean) / self.scale
        self.weights = np.zeros(z.shape[1])
        self.bias = 0.
        self.history = []
        for _ in range(self.steps):
            scores = z @ self.weights + self.bias
            if self.binary:
                error = sigmoid(scores) - y
                loss = np.logaddexp(0, scores) - scores * y
            else:
                error = scores - y
                loss = error ** 2 / 2
            self.history.append(float(loss.mean()))
            self.weights -= self.rate * z.T @ error / len(y)
            self.bias -= self.rate * error.mean()
        return self

    def predict(self, x):
        scores = ((np.asarray(x) - self.mean) / self.scale) @ self.weights + self.bias
        return sigmoid(scores) if self.binary else scores


if __name__ == "__main__":
    rng = np.random.default_rng(13)
    x = rng.normal(size=(500, 3))
    y = x @ [2, -3, 1] + rng.normal(0, .2, len(x))
    for binary in (False, True):
        target = (y > 0).astype(float) if binary else y
        model = LinearModel(binary).fit(x[:400], target[:400])
        p = model.predict(x[400:])
        if binary:
            print("Test accuracy", np.mean((p >= .5) == target[400:]))
        else:
            print("Test MAE", np.abs(p - target[400:]).mean())
