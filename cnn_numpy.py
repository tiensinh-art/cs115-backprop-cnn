"""
CNN nho cai dat bang NumPy: Conv2D -> ReLU -> MaxPool2D -> Flatten -> Dense -> Softmax + Cross-Entropy.
Moi lop co forward (luu gia tri can cho backward) va backward (nhan gradient tu lop sau, tra gradient ve lop truoc).
Quy uoc tensor: (N, C, H, W).
"""
import numpy as np


class Conv2D:
    def __init__(self, c_in, c_out, k, pad=0, rng=None):
        rng = rng or np.random.default_rng(0)
        scale = np.sqrt(2.0 / (c_in * k * k))           # khoi tao He
        self.K = rng.normal(0, scale, (c_out, c_in, k, k))
        self.b = np.zeros(c_out)
        self.k, self.pad = k, pad

    def forward(self, X):
        p = self.pad
        Xp = np.pad(X, ((0, 0), (0, 0), (p, p), (p, p)))
        self.Xp = Xp                                    # luu cho backward
        N, C, H, W = Xp.shape
        F, k = self.K.shape[0], self.k
        Ho, Wo = H - k + 1, W - k + 1
        Y = np.zeros((N, F, Ho, Wo))
        for i in range(Ho):
            for j in range(Wo):
                patch = Xp[:, :, i:i + k, j:j + k]      # (N, C, k, k)
                Y[:, :, i, j] = np.tensordot(patch, self.K, axes=([1, 2, 3], [1, 2, 3]))
        return Y + self.b[None, :, None, None]

    def backward(self, dY):
        Xp, K, k, p = self.Xp, self.K, self.k, self.pad
        N, F, Ho, Wo = dY.shape
        # (1) bias duoc cong vao moi vi tri -> cong don delta           (cong thuc 5.2)
        self.db = dY.sum(axis=(0, 2, 3))
        # (2) kernel dung o moi vi tri truot -> dK = tuong quan cheo(X, delta)   (5.3)
        self.dK = np.zeros_like(K)
        for i in range(Ho):
            for j in range(Wo):
                patch = Xp[:, :, i:i + k, j:j + k]
                self.dK += np.tensordot(dY[:, :, i, j], patch, axes=([0], [0]))
        # (3) dX = full convolution giua delta (dem 0 them k-1 o) va kernel xoay 180 do (5.5)
        Kr = K[:, :, ::-1, ::-1]
        dYp = np.pad(dY, ((0, 0), (0, 0), (k - 1, k - 1), (k - 1, k - 1)))
        dXp = np.zeros_like(Xp)
        for i in range(Xp.shape[2]):
            for j in range(Xp.shape[3]):
                win = dYp[:, :, i:i + k, j:j + k]       # (N, F, k, k)
                dXp[:, :, i, j] = np.tensordot(win, Kr, axes=([1, 2, 3], [0, 2, 3]))
        # (4) bo phan gradient ung voi vung dem (padding)
        return dXp[:, :, p:dXp.shape[2] - p, p:dXp.shape[3] - p] if p > 0 else dXp

    def params(self):
        return [(self.K, 'dK'), (self.b, 'db')]


class ReLU:
    def forward(self, X):
        self.mask = X > 0
        return X * self.mask

    def backward(self, dY):
        return dY * self.mask                           # cong max(0, x): chon duong

    def params(self):
        return []


class MaxPool2D:
    def __init__(self, s=2):
        self.s = s

    def forward(self, X):
        N, C, H, W = X.shape
        s = self.s
        Xr = X.reshape(N, C, H // s, s, W // s, s)
        Y = Xr.max(axis=(3, 5))
        # mat na vi tri max (neu hoa thi chia deu)
        self.mask = (Xr == Y[:, :, :, None, :, None])
        self.mask = self.mask / self.mask.sum(axis=(3, 5), keepdims=True)
        self.shape = X.shape
        return Y

    def backward(self, dY):
        dXr = self.mask * dY[:, :, :, None, :, None]    # gradient chi ve o lon nhat
        return dXr.reshape(self.shape)

    def params(self):
        return []


class Flatten:
    def forward(self, X):
        self.shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, dY):
        return dY.reshape(self.shape)

    def params(self):
        return []


class Dense:
    def __init__(self, d_in, d_out, rng=None):
        rng = rng or np.random.default_rng(1)
        self.W = rng.normal(0, np.sqrt(2.0 / d_in), (d_in, d_out))
        self.b = np.zeros(d_out)

    def forward(self, X):
        self.X = X
        return X @ self.W + self.b

    def backward(self, dY):
        self.dW = self.X.T @ dY
        self.db = dY.sum(axis=0)
        return dY @ self.W.T

    def params(self):
        return [(self.W, 'dW'), (self.b, 'db')]


def softmax_ce(Z, y):
    """Tra ve (loss trung binh, dL/dZ = (p - y_onehot)/N, P)."""
    Z = Z - Z.max(axis=1, keepdims=True)                # on dinh so hoc
    P = np.exp(Z)
    P /= P.sum(axis=1, keepdims=True)
    N = Z.shape[0]
    loss = -np.log(P[np.arange(N), y] + 1e-12).mean()
    dZ = P.copy()
    dZ[np.arange(N), y] -= 1
    return loss, dZ / N, P


class Net:
    def __init__(self, c_out=8, k=3, img=8, n_cls=10, seed=0):
        rng = np.random.default_rng(seed)
        self.conv = Conv2D(1, c_out, k, rng=rng)
        o = img - k + 1
        self.layers = [self.conv, ReLU(), MaxPool2D(2), Flatten(),
                       Dense(c_out * (o // 2) ** 2, n_cls, rng=rng)]

    def forward(self, X):
        for L in self.layers:
            X = L.forward(X)
        return X

    def loss_and_backward(self, X, y):
        Z = self.forward(X)
        loss, d, P = softmax_ce(Z, y)
        for L in reversed(self.layers):
            d = L.backward(d)
        return loss, P

    def step(self, lr):
        for L in self.layers:
            for P, g in L.params():
                P -= lr * getattr(L, g)
