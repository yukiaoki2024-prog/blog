"""記事（前半・後半）に載せた数値例の再現スクリプト。 python article_examples.py"""
import time
import numpy as np
from scipy.linalg import expm, sqrtm

np.set_printoptions(precision=4, suppress=True, linewidth=140)


def dmd(X, Xp, r):
    U, s, Vh = np.linalg.svd(X, full_matrices=False)
    U, s, V = U[:, :r], s[:r], Vh[:r].conj().T
    A_tilde = U.conj().T @ Xp @ V / s
    lam, W = np.linalg.eig(A_tilde)
    Phi = Xp @ V / s @ W
    return lam, Phi


def delay_embed(X, d):
    T = X.shape[1]
    return np.vstack([X[:, d - 1 - i: T - i] for i in range(d)])


def low_rank_system(rng, n=200, m=60):
    """200次元に埋め込んだ4モードの線形系（2章の数値例）。"""
    true = np.array([0.95 * np.exp(0.3j), 0.95 * np.exp(-0.3j),
                     0.99 * np.exp(1.1j), 0.99 * np.exp(-1.1j)])
    blk = lambda l: abs(l) * np.array([[np.cos(np.angle(l)), -np.sin(np.angle(l))],
                                       [np.sin(np.angle(l)), np.cos(np.angle(l))]])
    D = np.zeros((4, 4)); D[:2, :2] = blk(true[0]); D[2:, 2:] = blk(true[2])
    Q, _ = np.linalg.qr(rng.standard_normal((n, 4)))
    A = Q @ D @ Q.T
    S = [Q @ rng.standard_normal(4)]
    for _ in range(m - 1):
        S.append(A @ S[-1])
    return A, np.array(S).T, true


def ex1_tiny():
    print("\n=== 1章: 2x2 の例題 ===")
    A = np.array([[0.9, -0.2], [0.2, 0.9]])
    S = [np.array([1.0, 0.0])]
    for _ in range(4):
        S.append(A @ S[-1])
    S = np.array(S).T
    print("snapshots x1..x5 (columns):\n", S)
    A_hat = S[:, 1:] @ np.linalg.pinv(S[:, :-1])
    print("A_hat = X' X^+ :\n", A_hat)
    lam = np.linalg.eigvals(A_hat)
    print("eig:", lam, " |lam|:", np.abs(lam), " angle[rad]:", np.angle(lam))


def ex2_core():
    print("\n=== 2章: 4モードの復元, 重み, 予測, 計算時間 ===")
    rng = np.random.default_rng(0)
    A, S, true = low_rank_system(rng)
    lam, Phi = dmd(S[:, :39], S[:, 1:40], 4)          # 最初の40枚だけで当てはめる
    o = np.argsort(np.angle(lam))
    print("true     :", np.sort_complex(true))
    print("recovered:", np.sort_complex(lam))
    b = np.linalg.pinv(Phi) @ S[:, 0]
    print("|b|:", np.abs(b[o]), " |lam|:", np.abs(lam[o]))
    for k in (39, 59):                                 # 40枚目（学習の端）と60枚目（学習範囲の外）
        pred = (Phi * lam ** k) @ b
        print(f"snapshot {k+1}: relative error {np.linalg.norm(pred - S[:, k]) / np.linalg.norm(S[:, k]):.2e}")
    n, m = 100_000, 200
    Xbig = rng.standard_normal((n, 6)) @ rng.standard_normal((6, m)) + 0.01 * rng.standard_normal((n, m))
    t0 = time.time(); dmd(Xbig[:, :-1], Xbig[:, 1:], 6); t1 = time.time()
    print(f"n={n}, m={m}: DMD took {t1 - t0:.2f} s  (A itself would need {n*n*8/1e9:.0f} GB)")


def ex3_read():
    print("\n=== 3章: 固有値の換算, FFTとの比較 ===")
    lam, dt = 0.95 * np.exp(0.3j), 0.1
    w = np.log(lam) / dt
    print(f"omega = {w:.4f}; decay rate {-w.real:.3f}/s, half-life {np.log(2)/-w.real:.2f} s, "
          f"freq {w.imag/(2*np.pi):.3f} Hz, period {2*np.pi/w.imag:.2f} s")
    fs, T = 100.0, 2.0
    t = np.arange(int(fs * T)) / fs
    clean = np.sin(2 * np.pi * 5.0 * t) + 0.8 * np.sin(2 * np.pi * 5.3 * t + 1.0)
    F = np.abs(np.fft.rfft(clean)); f = np.fft.rfftfreq(len(t), 1 / fs)
    top = np.argsort(-F)[:4]
    print("FFT resolution:", f[1], "Hz; largest bins [Hz]:", f[np.sort(top)], " amplitudes:", F[np.sort(top)].round(1))
    rng = np.random.default_rng(1)
    for sigma in (0.0, 0.05, 0.3):
        est = []
        for _ in range(200 if sigma else 1):
            y = clean + sigma * rng.standard_normal(len(t))
            H = delay_embed(y[None, :], 50)
            lam, _ = dmd(H[:, :-1], H[:, 1:], 4)
            fr = np.sort(np.abs(np.angle(lam)) * fs / (2 * np.pi))[[0, 2]]
            est.append(fr)
        est = np.array(est)
        print(f"noise {sigma}: DMD freqs mean {est.mean(0).round(3)} sd {est.std(0).round(3)}")


def ex4_pitfalls():
    print("\n=== 4章: ランク, 遅れ段数, ノイズ補正, 平均除去 ===")
    rng = np.random.default_rng(0)
    A, S, true = low_rank_system(rng)
    Sn = S + 0.01 * rng.standard_normal(S.shape)
    X, Xp = Sn[:, :-1], Sn[:, 1:]
    s = np.linalg.svd(X, compute_uv=False)
    print("singular values (top 8):", s[:8].round(3))
    beta = min(X.shape) / max(X.shape)
    omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
    print(f"Gavish-Donoho: beta={beta:.3f}, omega={omega:.3f}, threshold={omega*np.median(s):.3f}, "
          f"rank kept={np.sum(s > omega*np.median(s))}")
    for r in (2, 4, 10):
        lam, _ = dmd(X, Xp, r)
        print(f"r={r:2d}: |lam| sorted desc:", np.sort(np.abs(lam))[::-1].round(3))

    # 遅れ段数: 1チャンネル・3周波数の信号
    t = np.arange(400) * 0.05
    y = np.sin(2 * np.pi * 0.7 * t) + 0.6 * np.sin(2 * np.pi * 1.9 * t + 0.4) + 0.4 * np.sin(2 * np.pi * 3.1 * t + 1.3)
    for d in (2, 4, 6, 8, 20):
        H = delay_embed(y[None, :], d)
        r = min(d, 6)
        lam, _ = dmd(H[:, :-1], H[:, 1:], r)
        fr = np.unique(np.round(np.abs(np.angle(lam)) / (2 * np.pi * 0.05), 3))
        print(f"delays={d:2d} (rank {np.linalg.matrix_rank(H, tol=1e-8)}): freqs {fr}")

    # ノイズ補正: 標準 / forward-backward / total least squares
    def variants(X, Xp, r):
        U = np.linalg.svd(X, full_matrices=False)[0][:, :r]
        Y, Yp = U.T @ X, U.T @ Xp
        Af = Yp @ np.linalg.pinv(Y)
        Ab = Y @ np.linalg.pinv(Yp)
        Afb = sqrtm(Af @ np.linalg.inv(Ab))
        if np.linalg.norm(Afb - Af) > np.linalg.norm(-Afb - Af):
            Afb = -Afb
        Uz = np.linalg.svd(np.vstack([Y, Yp]), full_matrices=False)[0]
        Atls = Uz[r:, :r] @ np.linalg.inv(Uz[:r, :r])
        return [np.sort(np.abs(np.linalg.eigvals(M))) for M in (Af, Afb, Atls)]
    rng = np.random.default_rng(0)
    A, S, true = low_rank_system(rng)
    out = []
    for _ in range(200):
        Sn = S + 0.05 * rng.standard_normal(S.shape)
        out.append(variants(Sn[:, :-1], Sn[:, 1:], 4))
    out = np.array(out).mean(axis=0)
    print("true |lam|:", np.sort(np.abs(true)))
    for name, v in zip(("standard", "forward-backward", "total least squares"), out):
        print(f"  {name:20s}: {v.round(3)}")

    # 平均を引いてフルランクでDMDすると、データに関係なく1のべき根になる
    rng = np.random.default_rng(3)
    m = 9
    Z = rng.standard_normal((50, m)).cumsum(axis=1)          # でたらめな（周期性のない）データ
    Zc = Z - Z.mean(axis=1, keepdims=True)
    lam, _ = dmd(Zc[:, :-1], Zc[:, 1:], m - 1)
    print("mean-subtracted full-rank DMD: |lam| =", np.abs(lam).round(6))
    print("  angles / (2pi/m):", np.sort(np.angle(lam) / (2 * np.pi / m)).round(4))


def ex5_koopman():
    print("\n=== 5章: 観測量を足すと線形になる例 ===")
    mu, la, dt = -0.05, -1.0, 0.1
    K = np.array([[mu, 0, 0], [0, la, -la], [0, 0, 2 * mu]])
    M = expm(K * dt)
    rng = np.random.default_rng(0)
    def traj(x0, n):
        y = np.array([x0[0], x0[1], x0[0] ** 2]); out = [y]
        for _ in range(n - 1):
            y = M @ y; out.append(y)
        return np.array(out).T                       # (x1, x2, x1^2) の厳密な軌道
    pairs0, pairs1 = [], []
    for _ in range(20):                              # 20本の短い軌道を束ねる
        Y = traj(rng.uniform(-2, 2, 2), 30)
        pairs0.append(Y[:, :-1]); pairs1.append(Y[:, 1:])
    Y0, Y1 = np.hstack(pairs0), np.hstack(pairs1)
    A3 = Y1 @ np.linalg.pinv(Y0)
    A2 = Y1[:2] @ np.linalg.pinv(Y0[:2])
    print("continuous eigs, observables (x1,x2,x1^2):", np.sort(np.log(np.linalg.eigvals(A3).real) / dt).round(4),
          " expected:", sorted([mu, la, 2 * mu]))
    print("continuous eigs, observables (x1,x2)     :", np.sort(np.log(np.linalg.eigvals(A2).astype(complex)) / dt).round(4))
    Yt = traj(np.array([1.8, -1.0]), 51)             # 学習に使っていない初期値, 5秒先まで
    p3, p2 = Yt[:, 0].copy(), Yt[:2, 0].copy()
    for _ in range(50):
        p3, p2 = A3 @ p3, A2 @ p2
    print(f"x2 at t=5s: true {Yt[1, -1]:.4f}, lifted model {p3[1]:.4f}, 2D linear model {p2[1]:.4f}")
    e3 = [np.abs((np.linalg.matrix_power(A3, k) @ Yt[:, 0])[1] - Yt[1, k]) for k in range(51)]
    e2 = [np.abs((np.linalg.matrix_power(A2, k) @ Yt[:2, 0])[1] - Yt[1, k]) for k in range(51)]
    print(f"max |error| of x2 over 5 s: lifted {max(e3):.2e}, 2D linear {max(e2):.3f} (x2 range {Yt[1].min():.2f}..{Yt[1].max():.2f})")


def ex6_apps():
    print("\n=== 6章: 背景分離, DMDc ===")
    rng = np.random.default_rng(0)
    h = w = 40; m = 120
    yy, xx = np.mgrid[0:h, 0:w]
    bg = sum(a * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s ** 2))
             for a, cx, cy, s in [(1.0, 8, 10, 6), (0.7, 30, 25, 9), (0.5, 20, 35, 5)]).ravel()
    for label, gain in [("背景が完全に静止", np.ones(m)),
                        ("背景の明るさがゆっくり変わる", 1 + 0.4 * np.sin(2 * np.pi * np.arange(m) / 300))]:
        frames, fgs = [], []
        for k in range(m):
            cx = 3 + 34 * k / (m - 1); cy = 20 + 8 * np.sin(k / 12)
            fg = 1.5 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 2.0 ** 2)).ravel()
            frames.append(gain[k] * bg + fg + 0.02 * rng.standard_normal(h * w)); fgs.append(fg)
        X = np.array(frames).T; FG = np.array(fgs).T; BG = np.outer(bg, gain)
        lam, Phi = dmd(X[:, :-1], X[:, 1:], 15)
        b = np.linalg.pinv(Phi) @ X[:, 0]
        om = np.log(lam.astype(complex))
        slow = np.abs(om) < 0.02                       # 1フレームあたりの |omega| が小さいモードを背景とみなす
        back = np.real((Phi[:, slow] * b[slow]) @ np.exp(np.outer(om[slow], np.arange(m))))
        print(f"[{label}] 背景とみなしたモード数 {slow.sum()}, その lambda = {lam[slow].round(4)}")
        print(f"   次に小さい |omega| = {np.sort(np.abs(om))[slow.sum()]:.4f}")
        err = lambda E: np.linalg.norm(E - BG) / np.linalg.norm(BG)
        print(f"   背景の相対誤差: DMD {err(back):.3f} / 全フレームの時間平均 {err(np.repeat(X.mean(1, keepdims=True), m, 1)):.3f}")
        print(f"   前景（元画像 - 背景）と真の前景の相関: {np.corrcoef((X - back).ravel(), FG.ravel())[0, 1]:.3f}")

    A = np.array([[1.5, 0.0], [0.0, 0.1]]); B = np.array([[1.0], [0.0]])
    naive, dmdc = [], []
    for trial in range(200):
        x = np.array([1.0, 1.0]); xs, us = [x], []
        for k in range(100):
            u = np.array([-1.0 * x[0] + 0.1 * rng.standard_normal()])   # フィードバック u = -x1 に小さな揺さぶりを足す
            x = A @ x + B @ u + 0.01 * rng.standard_normal(2)
            us.append(u); xs.append(x)
        Xs = np.array(xs).T; Us = np.array(us).T
        naive.append(np.sort(np.linalg.eigvals(Xs[:, 1:] @ np.linalg.pinv(Xs[:, :-1])).real))
        G = Xs[:, 1:] @ np.linalg.pinv(np.vstack([Xs[:, :-1], Us]))
        dmdc.append(np.r_[np.sort(np.linalg.eigvals(G[:, :2]).real), G[:, 2]])
    naive, dmdc = np.array(naive), np.array(dmdc)
    print("真の固有値（入力なしの系）: [0.1, 1.5]; フィードバック込みの見かけの系: [0.1, 0.5]")
    print("  入力を無視したDMD: 平均", naive.mean(0).round(3), "標準偏差", naive.std(0).round(3))
    print("  DMDc の A の固有値: 平均", dmdc[:, :2].mean(0).round(3), "標準偏差", dmdc[:, :2].std(0).round(3))
    print("  DMDc の B: 平均", dmdc[:, 2:].mean(0).round(3), "（真値 [1, 0]）")


if __name__ == "__main__":
    ex1_tiny(); ex2_core(); ex3_read(); ex4_pitfalls(); ex5_koopman(); ex6_apps()
