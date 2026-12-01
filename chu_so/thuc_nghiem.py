"""
Thuc nghiem nhan dang chu so viet tay (tap digits 8x8 cua scikit-learn), Phan 6 cua bao cao:
  0. Kiem tra lai cac vi du tinh tay (muc 5.4 va 5.8)
  1. Gradient checking (muc 6.3)
  2. Doi chieu voi PyTorch autograd (muc 6.4)
  3. Huan luyen thu tren tap digits cua scikit-learn (muc 6.5)
  4. Do toc do NumPy vs PyTorch (muc 6.6)

Chay:  python thuc_nghiem.py            (chay tat ca)
       python thuc_nghiem.py 1 3        (chi chay buoc 1 va 3)
Ket qua (bang, hinh) duoc luu trong thu muc ketqua/.
"""
import os
import sys
import time

import numpy as np

# cnn_numpy.py nam o thu muc goc cua repo (dung chung cho ca hai thuc nghiem)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cnn_numpy import Conv2D, MaxPool2D, ReLU, Net, softmax_ce  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ketqua")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- 0. vi du tinh tay
def vi_du_tinh_tay():
    print("=== 0. Kiem tra vi du tinh tay ===")
    X = np.array([[1, 2, 0, 1], [0, 1, 3, 1], [2, 1, 0, 2], [1, 0, 1, 1]], float)

    # Muc 5.4: kernel 2x2, delta 3x3
    conv = Conv2D(1, 1, 2)
    conv.K[0, 0] = np.array([[1, 0], [-1, 2]], float)
    Y = conv.forward(X[None, None])
    delta = np.array([[1, 0, -1], [2, 1, 0], [0, -1, 1]], float)
    dX = conv.backward(delta[None, None])
    print("Y (Hinh 4.1):\n", Y[0, 0])
    print("dL/db =", conv.db[0], "  dL/dK:\n", conv.dK[0, 0])
    print("dL/dX:\n", dX[0, 0])

    # Muc 5.8: conv 3x3 + b=0.5 -> ReLU -> maxpool 2x2 -> L = 1/2 (s - 1)^2
    conv = Conv2D(1, 1, 3)
    conv.K[0, 0] = np.array([[1, 0, -1], [0, 1, 0], [-1, 0, 1]], float)
    conv.b[:] = 0.5
    relu, pool = ReLU(), MaxPool2D(2)
    s = pool.forward(relu.forward(conv.forward(X[None, None])))[0, 0, 0, 0]
    L = 0.5 * (s - 1) ** 2
    dX = conv.backward(relu.backward(pool.backward(np.full((1, 1, 1, 1), s - 1))))
    print(f"\nVi du 5.8: s = {s}, L = {L}")
    print("dL/db =", conv.db[0], "\ndL/dK:\n", conv.dK[0, 0], "\ndL/dX:\n", dX[0, 0])


# ---------------------------------------------------------------- 1. gradient checking
def sai_so_tuong_doi(a, b):
    return np.max(np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), 1e-8))


def gradient_so(f, P, h=1e-5):
    """Dao ham so bang sai phan trung tam, thay doi P tai cho roi tra lai."""
    g = np.zeros_like(P)
    for idx in np.ndindex(P.shape):
        old = P[idx]
        P[idx] = old + h
        lp = f()
        P[idx] = old - h
        lm = f()
        P[idx] = old
        g[idx] = (lp - lm) / (2 * h)
    return g


def gradient_checking():
    print("\n=== 1. Gradient checking ===")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 1, 8, 8))
    y = rng.integers(0, 10, size=4)
    net = Net(seed=0)
    net.loss_and_backward(X, y)
    loss_fn = lambda: softmax_ce(net.forward(X), y)[0]
    dense = net.layers[-1]
    rows = []
    for ten, layer, P, g in [("Kernel lop tich chap K", net.conv, net.conv.K, "dK"),
                             ("Bias lop tich chap b", net.conv, net.conv.b, "db"),
                             ("Trong so lop ket noi day du W", dense, dense.W, "dW"),
                             ("Bias lop ket noi day du", dense, dense.b, "db")]:
        g_bp = getattr(layer, g).copy()
        g_so = gradient_so(loss_fn, P)
        eps = sai_so_tuong_doi(g_bp, g_so)
        rows.append((ten, "x".join(map(str, P.shape)), eps))
        print(f"{ten:32s} {str(P.shape):16s} eps = {eps:.1e}")

    # Kiem tra rieng dL/dX khi co padding, nhieu kenh
    conv = Conv2D(2, 3, 3, pad=1, rng=rng)
    Xc = rng.normal(size=(2, 2, 5, 5))
    G = rng.normal(size=(2, 3, 5, 5))            # L = sum(Y * G)  => dL/dY = G
    conv.forward(Xc)
    dX = conv.backward(G)
    dX_so = gradient_so(lambda: np.sum(conv.forward(Xc) * G), Xc)
    eps = sai_so_tuong_doi(dX, dX_so)
    print(f"dL/dX (2 kenh, 3 bo loc, padding 1): eps = {eps:.1e}")
    return rows


# ---------------------------------------------------------------- 2. PyTorch
def doi_chieu_pytorch():
    print("\n=== 2. Doi chieu voi PyTorch ===")
    try:
        import torch
        import torch.nn.functional as Fn
    except ImportError:
        print("Chua cai PyTorch: pip install torch  -> bo qua buoc nay")
        return
    rng = np.random.default_rng(1)
    X = rng.normal(size=(8, 1, 8, 8))
    y = rng.integers(0, 10, size=8)
    net = Net(seed=0)
    net.loss_and_backward(X, y)
    dense = net.layers[-1]

    K = torch.tensor(net.conv.K, requires_grad=True)
    b = torch.tensor(net.conv.b, requires_grad=True)
    W = torch.tensor(dense.W.T.copy(), requires_grad=True)   # PyTorch luu W dang (out, in)
    bd = torch.tensor(dense.b, requires_grad=True)
    Z = Fn.relu(Fn.conv2d(torch.tensor(X), K, b))
    Z = Fn.max_pool2d(Z, 2).flatten(1)
    loss = Fn.cross_entropy(Fn.linear(Z, W, bd), torch.tensor(y))
    loss.backward()

    for ten, a, t in [("Kernel lop tich chap", net.conv.dK, K.grad),
                      ("Bias lop tich chap", net.conv.db, b.grad),
                      ("Trong so lop ket noi day du", dense.dW, W.grad.T),
                      ("Bias lop ket noi day du", dense.db, bd.grad)]:
        print(f"{ten:30s} chenh lech lon nhat = {np.abs(a - t.numpy()).max():.1e}")


# ---------------------------------------------------------------- 3. huan luyen
def huan_luyen(lr=0.1, batch=32, epochs=20, seed=0):
    print("\n=== 3. Huan luyen thu tren tap digits ===")
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    d = load_digits()
    X = (d.images / 16.0)[:, None, :, :]          # chuan hoa ve [0, 1], dang (N, 1, 8, 8)
    y = d.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    print(f"Huan luyen: {len(Xtr)} anh, kiem tra: {len(Xte)} anh")

    net = Net(seed=seed)
    rng = np.random.default_rng(seed)
    acc = lambda Xs, ys: (net.forward(Xs).argmax(1) == ys).mean() * 100
    lich_su = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        idx = rng.permutation(len(Xtr))
        tong = 0.0
        for s in range(0, len(Xtr), batch):
            bi = idx[s:s + batch]
            loss, _ = net.loss_and_backward(Xtr[bi], ytr[bi])   # luot xuoi + luot nguoc
            net.step(lr)                                        # Gradient Descent
            tong += loss * len(bi)
        lich_su.append((ep, tong / len(Xtr), acc(Xtr, ytr), acc(Xte, yte)))
        print(f"Epoch {ep:2d}: loss = {lich_su[-1][1]:.3f}  "
              f"acc train = {lich_su[-1][2]:.1f}%  acc test = {lich_su[-1][3]:.1f}%")
    print(f"Thoi gian: {time.time() - t0:.1f} s")

    with open(os.path.join(OUT, "huan_luyen.csv"), "w", encoding="utf-8") as f:
        f.write("epoch,loss,acc_train,acc_test\n")
        for r in lich_su:
            f.write("%d,%.4f,%.2f,%.2f\n" % r)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        e, l, a1, a2 = zip(*lich_su)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        ax[0].plot(e, l); ax[0].set(title="Loss tren tap huan luyen", xlabel="Epoch", ylabel="Cross-entropy")
        ax[1].plot(e, a1, label="Huan luyen"); ax[1].plot(e, a2, label="Kiem tra")
        ax[1].set(title="Do chinh xac", xlabel="Epoch", ylabel="%"); ax[1].legend()
        for a in ax:
            a.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "huan_luyen.png"), dpi=150)
        print("Da luu ketqua/huan_luyen.png va ketqua/huan_luyen.csv")
    except ImportError:
        print("Chua cai matplotlib -> chi luu file CSV")


# ---------------------------------------------------------------- 4. toc do
def do_toc_do(lap=50, vong=7):
    """Do `vong` lan, moi lan lap `lap` luot, bao cao trung vi (it bi anh huong boi tai may)."""
    print("\n=== 4. Toc do mot luot xuoi + nguoc (batch 32, trung vi %d lan do) ===" % vong)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(32, 1, 8, 8))
    y = rng.integers(0, 10, size=32)
    net = Net(seed=0)

    def do(f):
        f()                                         # chay nong 1 lan
        kq = []
        for _ in range(vong):
            t0 = time.perf_counter()
            for _ in range(lap):
                f()
            kq.append((time.perf_counter() - t0) / lap * 1000)
        return float(np.median(kq))

    t_np = do(lambda: net.loss_and_backward(X, y))
    print(f"NumPy  : {t_np:.2f} ms")
    try:
        import torch
        import torch.nn.functional as Fn
        K = torch.tensor(net.conv.K, requires_grad=True)
        b = torch.tensor(net.conv.b, requires_grad=True)
        W = torch.tensor(net.layers[-1].W.T.copy(), requires_grad=True)
        bd = torch.tensor(net.layers[-1].b, requires_grad=True)
        Xt, yt = torch.tensor(X), torch.tensor(y)

        def buoc_torch():
            Z = Fn.max_pool2d(Fn.relu(Fn.conv2d(Xt, K, b)), 2).flatten(1)
            Fn.cross_entropy(Fn.linear(Z, W, bd), yt).backward()

        t_pt = do(buoc_torch)
        print(f"PyTorch: {t_pt:.2f} ms   (NumPy cham hon {t_np / t_pt:.1f} lan)")
    except ImportError:
        pass


if __name__ == "__main__":
    buoc = set(sys.argv[1:]) or {"0", "1", "2", "3", "4"}
    if "0" in buoc: vi_du_tinh_tay()
    if "1" in buoc: gradient_checking()
    if "2" in buoc: doi_chieu_pytorch()
    if "3" in buoc: huan_luyen()
    if "4" in buoc: do_toc_do()
