"""
Thuc nghiem ung dung: phan loai X-quang nguc (binh thuong / viem phoi) bang CNN NumPy.

Du lieu: PneumoniaMNIST (MedMNIST v2) - ban thu nho 28x28 cua bo
"Chest X-Ray Images (Pneumonia)" tren Kaggle (Kermany et al., Cell 2018).
Lan chay dau, chuong trinh tu tai (khoang 4 MB) tu Zenodo ve viem_phoi/data/pneumoniamnist.npz:
  https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1
Giay phep du lieu: CC BY 4.0.

Chay:  python thuc_nghiem_viem_phoi.py
Ket qua luu trong ketqua/: viem_phoi.csv, viem_phoi.png, viem_phoi_mau.png, viem_phoi_ketqua.txt

Luu y: mo hinh chi de minh hoa thuat toan lan truyen nguoc, KHONG co gia tri chan doan.
"""
import os
import sys
import time
import urllib.request

import numpy as np

GOC = os.path.dirname(os.path.abspath(__file__))
# cnn_numpy.py nam o thu muc goc cua repo (dung chung cho ca hai thuc nghiem)
sys.path.insert(0, os.path.dirname(GOC))
from cnn_numpy import Net, softmax_ce  # noqa: E402

OUT = os.path.join(GOC, "ketqua")
os.makedirs(OUT, exist_ok=True)
TEN_LOP = ["Binh thuong", "Viem phoi"]          # nhan 0, 1
URL_DU_LIEU = "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1"


def nap_du_lieu():
    tep = os.path.join(GOC, "data", "pneumoniamnist.npz")
    if not os.path.exists(tep):
        os.makedirs(os.path.dirname(tep), exist_ok=True)
        print("Dang tai PneumoniaMNIST (~4 MB) tu Zenodo ...")
        urllib.request.urlretrieve(URL_DU_LIEU, tep)
    d = np.load(tep)
    tach = {}
    for phan in ("train", "val", "test"):
        X = d[f"{phan}_images"].astype(np.float64)[:, None] / 255.0   # (N, 1, 28, 28), [0, 1]
        y = d[f"{phan}_labels"].ravel().astype(int)
        tach[phan] = (X, y)
        print(f"{phan:5s}: {len(y)} anh, binh thuong = {np.sum(y == 0)}, viem phoi = {np.sum(y == 1)}")
    return tach


def du_doan(net, X, lo=256):
    """Xac suat lop 'viem phoi' cho tung anh (chay theo lo de tiet kiem bo nho)."""
    P = []
    for s in range(0, len(X), lo):
        Z = net.forward(X[s:s + lo])
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        P.append(E[:, 1] / E.sum(axis=1))
    return np.concatenate(P)


def auc(y, p):
    """Dien tich duoi duong ROC = xac suat mot anh viem phoi duoc cham diem cao hon mot anh binh thuong."""
    order = np.argsort(p)
    r = np.empty(len(p))
    r[order] = np.arange(1, len(p) + 1)
    for v in np.unique(p):                          # xu ly diem bang nhau: hang trung binh
        m = p == v
        r[m] = r[m].mean()
    n1, n0 = np.sum(y == 1), np.sum(y == 0)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def danh_gia(y, p, nguong=0.5):
    yh = (p >= nguong).astype(int)
    TP = np.sum((yh == 1) & (y == 1)); TN = np.sum((yh == 0) & (y == 0))
    FP = np.sum((yh == 1) & (y == 0)); FN = np.sum((yh == 0) & (y == 1))
    return dict(acc=(TP + TN) / len(y) * 100, sens=TP / (TP + FN) * 100, spec=TN / (TN + FP) * 100,
                auc=auc(y, p), TP=TP, TN=TN, FP=FP, FN=FN)


def gradient_check_xquang(Xtr, ytr):
    """Gradient checking kernel lop tich chap tren 4 anh X-quang that."""
    net = Net(img=28, n_cls=2, seed=0)
    X, y = Xtr[:4], ytr[:4]
    net.loss_and_backward(X, y)
    g_bp = net.conv.dK.copy()
    g_so = np.zeros_like(g_bp)
    h = 1e-5
    for idx in np.ndindex(g_bp.shape):
        o = net.conv.K[idx]
        net.conv.K[idx] = o + h; lp = softmax_ce(net.forward(X), y)[0]
        net.conv.K[idx] = o - h; lm = softmax_ce(net.forward(X), y)[0]
        net.conv.K[idx] = o
        g_so[idx] = (lp - lm) / (2 * h)
    eps = np.max(np.abs(g_bp - g_so) / np.maximum(np.abs(g_bp) + np.abs(g_so), 1e-8))
    print(f"Gradient checking kernel (4 anh X-quang 28x28): eps = {eps:.1e}")
    return eps


def ve_anh_mau(X, y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 6, figsize=(9, 3.3))
    for hang, lop in enumerate((0, 1)):
        idx = np.where(y == lop)[0][:6]
        for c, i in enumerate(idx):
            ax[hang, c].imshow(X[i, 0], cmap="gray")
            ax[hang, c].axis("off")
        ax[hang, 0].set_title(TEN_LOP[lop], loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "viem_phoi_mau.png"), dpi=150)
    plt.close(fig)


def huan_luyen(lr=0.05, batch=32, epochs=20, seed=0):
    D = nap_du_lieu()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = D["train"], D["val"], D["test"]
    ve_anh_mau(Xtr, ytr)
    eps = gradient_check_xquang(Xtr, ytr)

    net = Net(img=28, n_cls=2, seed=seed)       # Conv 3x3 (8 bo loc) -> ReLU -> MaxPool -> FC 2 lop
    rng = np.random.default_rng(seed)
    lich_su, tot_nhat, tham_so_tot = [], -1, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        idx = rng.permutation(len(Xtr))
        tong = 0.0
        for s in range(0, len(Xtr), batch):
            bi = idx[s:s + batch]
            loss, _ = net.loss_and_backward(Xtr[bi], ytr[bi])
            net.step(lr)
            tong += loss * len(bi)
        dtr = danh_gia(ytr, du_doan(net, Xtr))
        dva = danh_gia(yva, du_doan(net, Xva))
        lich_su.append((ep, tong / len(Xtr), dtr["acc"], dva["acc"], dva["auc"]))
        print(f"Epoch {ep:2d}: loss = {lich_su[-1][1]:.3f}  acc train = {dtr['acc']:.1f}%  "
              f"acc val = {dva['acc']:.1f}%  AUC val = {dva['auc']:.3f}")
        if dva["auc"] > tot_nhat:                  # chon mo hinh theo AUC tren tap validation
            tot_nhat = dva["auc"]
            tham_so_tot = (ep, [P.copy() for L in net.layers for P, _ in L.params()])
    t_train = time.time() - t0

    # nap lai tham so cua epoch tot nhat, danh gia tren tap test (chi lam MOT lan)
    ep_tot, ds = tham_so_tot
    it = iter(ds)
    for L in net.layers:
        for P, _ in L.params():
            P[...] = next(it)
    dte = danh_gia(yte, du_doan(net, Xte))

    with open(os.path.join(OUT, "viem_phoi.csv"), "w", encoding="utf-8") as f:
        f.write("epoch,loss,acc_train,acc_val,auc_val\n")
        for r in lich_su:
            f.write("%d,%.4f,%.2f,%.2f,%.4f\n" % r)
    bao_cao = (f"gradient_check_eps={eps:.2e}\nthoi_gian_huan_luyen_s={t_train:.1f}\n"
               f"epoch_tot_nhat={ep_tot}\nauc_val_tot_nhat={tot_nhat:.4f}\n"
               f"TEST: acc={dte['acc']:.2f} sens={dte['sens']:.2f} spec={dte['spec']:.2f} "
               f"auc={dte['auc']:.4f}\nTP={dte['TP']} FN={dte['FN']} FP={dte['FP']} TN={dte['TN']}\n")
    with open(os.path.join(OUT, "viem_phoi_ketqua.txt"), "w", encoding="utf-8") as f:
        f.write(bao_cao)
    print(f"\nThoi gian huan luyen: {t_train:.1f} s, epoch tot nhat (theo AUC val): {ep_tot}")
    print(bao_cao)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e, l, a1, a2, au = zip(*lich_su)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(e, l); ax[0].set(title="Loss tap huan luyen", xlabel="Epoch")
    ax[1].plot(e, a1, label="Huan luyen"); ax[1].plot(e, a2, label="Validation")
    ax[1].set(title="Do chinh xac (%)", xlabel="Epoch"); ax[1].legend()
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "viem_phoi.png"), dpi=150)


if __name__ == "__main__":
    huan_luyen()
