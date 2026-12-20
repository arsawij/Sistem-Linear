# Piezoelectric actuator: Problems 5-9 (G(s) from Indrawanto et al.)
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A, TWO_SIG, WN2 = 2.74e5, 7.14, 9.78e5   # G(s)=A/(s^2+7.14s+9.78e5)
wn = np.sqrt(WN2)
sig = TWO_SIG / 2
wd = np.sqrt(WN2 - sig**2)
zeta = sig / wn
K0 = A / WN2                             # DC gain (um/V)
U0, T, T0 = 1.0, 0.5, 2.0       # 1 V pulse, 0.5 s wide, period 2 s
w0 = 2 * np.pi / T0

def G(w):
    """Frequency response G(jw) in um/V."""
    return A / (WN2 - w**2 + 2j * sig * w)

def step(t):
    t = np.asarray(t, float)
    c = np.cos(wd * t) + sig / wd * np.sin(wd * t)
    return np.where(t >= 0, K0 * (1 - np.exp(-sig * t) * c), 0.0)

def impulse(t):
    t = np.asarray(t, float)
    g = A / wd * np.exp(-sig * t) * np.sin(wd * t)
    return np.where(t >= 0, g, 0.0)

def pulse_in(t):
    t = np.asarray(t, float)
    return np.where((t >= 0) & (t < T), U0, 0.0)

def pulse_out(t):
    return U0 * (step(t) - step(t - T))

def X_ctft(w):
    return (U0 * T * np.exp(-1j * w * T / 2)
            * np.sinc(w * T / 2 / np.pi))

def X_fs(n):
    """Exponential Fourier coefficients of the periodic pulse."""
    n = np.asarray(n, float)
    out = np.full(n.shape, U0 * T / T0, complex)
    k = n != 0
    out[k] = U0 * (1 - np.exp(-1j * n[k] * w0 * T)) \
        / (1j * n[k] * w0 * T0)
    return out

def partial_sum(c, N, t):
    """Real signal from c[0..N] (c[-n] = conj(c[n]))."""
    n = np.arange(1, N + 1)
    ph = np.exp(1j * np.outer(t, n * w0))
    return c[0].real + 2 * np.real(ph @ c[1:N + 1])

def rel_rms_error(c, P):
    """Truncation error vs N from Parseval's relation."""
    tail = np.concatenate(([0.0], np.cumsum(np.abs(c[1:])**2)))
    kept = np.abs(c[0])**2 + 2 * tail
    return np.sqrt(np.clip(P - kept, 0, None) / P)

# ---------------- numbers used in the report ----------------
nmax = 400_000
n = np.arange(nmax + 1)
Xn = X_fs(n)
Yn = G(n * w0) * Xn
Px = U0**2 * T / T0
Py = np.abs(Yn[0])**2 + 2 * np.sum(np.abs(Yn[1:])**2)
ex = rel_rms_error(Xn, Px)
ey = rel_rms_error(Yn, Py)

t = np.linspace(0, T0, 400_001)
y = pulse_out(t)
v = WN2 - 2 * sig**2                       # for -3 dB bandwidth
w_bw = np.sqrt((2 * v + np.sqrt(4 * v**2 + 4 * WN2**2)) / 2)
res = {
    "wn": wn, "sigma": sig, "wd": wd, "fd_Hz": wd / 2 / np.pi,
    "zeta": zeta, "K0": K0, "A/wd": A / wd,
    "peak_step": step(np.pi / wd), "tp_ms": np.pi / wd * 1e3,
    "OS_%": 100 * np.exp(-np.pi * sig / wd), "ts_2%": 4 / sig,
    "wr": np.sqrt(WN2 - 2 * sig**2), "Mr": abs(G(np.sqrt(v))),
    "w_bw": w_bw, "y_max": y.max(), "y_min": y.min(),
    "y(T-)": pulse_out(T - 1e-9), "y(T0)": pulse_out(T0),
    "n_res": wd / w0,
}
for N in (10, 50, 300, 400, 1000):
    res[f"ex_{N}"], res[f"ey_{N}"] = ex[N], ey[N]
for thr in (0.05, 0.02, 0.01):
    res[f"Nx<{thr}"] = int(np.argmax(ex < thr))
    res[f"Ny<{thr}"] = int(np.argmax(ey < thr))
for key, val in res.items():
    print(f"{key:>10s} = {val:.6g}")

# ---------------- figures ----------------
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "stix",
    "font.serif": ["STIXGeneral", "Times New Roman"],
    "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 0.9,
    "xtick.direction": "in", "ytick.direction": "in",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
C1, C2, C3 = "#1f3b73", "#b0302a", "#5a8f29"
out = "figures/"
os.makedirs(out, exist_ok=True)
um = r"$\mu$m"
WLAB = r"Angular frequency $\omega$ (rad/s)"
RELAB = r"Re$\{s\}$ (s$^{-1}$)"

def fig(rows=1, h=1.75, **kw):
    f, ax = plt.subplots(rows, 1, figsize=(3.45, h), **kw)
    for a in np.atleast_1d(ax):
        a.grid(True, lw=0.3, alpha=0.5)
    return f, ax

def save(f, name):
    f.savefig(out + name, dpi=600)
    plt.close(f)

# impulse and step responses (Problem 9(a))
ts = np.linspace(0, 0.05, 20_001)
f, a = fig()
a.plot(ts * 1e3, impulse(ts), color=C1)
a.set(xlim=(0, 50), xlabel="Time (ms)",
      ylabel=f"Impulse response ({um}/(V$\\cdot$s))")
save(f, "p9a_impulse.pdf")

f, a = fig()
a.plot(ts * 1e3, step(ts), color=C1, label="Step response")
a.axhline(K0, ls="--", lw=0.7, color="0.4",
          label=f"Steady state (0.28 {um})")
a.set(xlim=(0, 50), ylim=(0, 0.6), xlabel="Time (ms)",
      ylabel=f"Displacement ({um})")
a.legend(loc="lower right", fontsize=6.5)
save(f, "p9a_step_50ms.pdf")

tl = np.linspace(0, 1.5, 300_001)
env = K0 * np.exp(-sig * tl)
f, a = fig()
a.plot(tl * 1e3, step(tl), color=C1, lw=0.25, rasterized=True,
       label="Step response")
a.plot(tl * 1e3, K0 + env, "--", color=C2, lw=0.8,
       label=r"Envelope $0.28(1\pm e^{-3.57t})$")
a.plot(tl * 1e3, K0 - env, "--", color=C2, lw=0.8)
a.set(xlim=(0, 1500), ylim=(0, 0.6), xlabel="Time (ms)",
      ylabel=f"Displacement ({um})")
a.legend(loc="upper right", fontsize=6.5)
save(f, "p9a_step_1500ms.pdf")

# rectangular-pulse response in time (Problem 5(a))
f, ax = fig(3, 3.3)
ax[0].plot(t, pulse_in(t) * K0, color="0.55", lw=0.8,
           label=r"$K_0\,x(t)$")
ax[0].plot(t, y, color=C1, lw=0.25, rasterized=True, label="$y(t)$")
ax[0].set(xlim=(0, T0), ylim=(-0.35, 0.6), xlabel="Time (s)",
          ylabel=f"Displ. ({um})")
ax[0].legend(loc="upper right", fontsize=6.5, ncol=2)
for a, t1, lab in ((ax[1], 0.0, "on"), (ax[2], T, "off")):
    tz = np.linspace(t1 - 0.005, t1 + 0.03, 20_001)
    a.plot((tz - t1) * 1e3, pulse_in(tz) * K0, color="0.55", lw=0.8)
    a.plot((tz - t1) * 1e3, pulse_out(tz), color=C1)
    a.set(xlim=(-5, 30), ylim=(-0.35, 0.6),
          ylabel=f"Displ. ({um})",
          xlabel=f"Time after switch-{lab} (ms)")
f.tight_layout(h_pad=0.4)
save(f, "p5a_pulse_time.pdf")

# s-plane of Y(s) for the pulse (Problem 5(b))
f, ax = plt.subplots(1, 2, figsize=(3.45, 2.0))
k = np.arange(-90, 91)
k = k[k != 0]
for a, ylim in ((ax[0], 1200), (ax[1], None)):
    a.grid(True, lw=0.3, alpha=0.5)
    a.axvline(0, color="k", lw=0.5)
    a.plot(np.zeros_like(k), k * 2 * np.pi / T, "o", ms=2.2,
           mfc="none", mec=C3, mew=0.6, label="Zeros")
    a.plot([-sig, -sig], [wd, -wd], "x", ms=5, mew=1.1, color=C2,
           label="Poles")
    a.set_xlabel(r"Re$\{s\}$ (s$^{-1}$)")
ax[0].set(xlim=(-8, 3), ylim=(-1200, 1200),
          ylabel=r"Im$\{s\}$ (rad/s)", title="(a) full view")
ax[1].set(xlim=(-8, 3), ylim=(940, 1040), title="(b) near the pole")
ax[1].legend(loc="lower left", fontsize=6)
f.tight_layout(w_pad=0.6)
save(f, "p5b_pulse_splane.pdf")

# CTFT of input, frequency response, output (Problem 5(c))
w = np.logspace(0, 4, 40_001)
f, ax = fig(3, 3.4, sharex=True)
ax[0].loglog(w, np.abs(X_ctft(w)), color="0.4", lw=0.5)
ax[0].set(ylabel=r"$|X(j\omega)|$ (V$\cdot$s)", ylim=(1e-6, 1))
ax[1].loglog(w, np.abs(G(w)), color=C2)
ax[1].set(ylabel=f"$|G(j\\omega)|$ ({um}/V)", ylim=(1e-3, 1e2))
ax[2].loglog(w, np.abs(G(w) * X_ctft(w)), color=C1, lw=0.5)
ax[2].set(ylabel=f"$|Y(j\\omega)|$ ({um}$\\cdot$s)",
          ylim=(1e-9, 1), xlabel=WLAB)
for a in ax:
    a.axvline(wd, ls=":", lw=0.7, color="k")
f.tight_layout(h_pad=0.3)
save(f, "p5c_pulse_ctft.pdf")

# Fourier-series coefficients (Problem 6)
nn = np.arange(0, 601)
f, ax = fig(2, 2.6, sharex=True)
for a, c, col, lab in ((ax[0], Xn, "0.35", r"$|X_n|$ (V)"),
                       (ax[1], Yn, C1, f"$|Y_n|$ ({um})")):
    m = np.abs(c[nn]) > 1e-12
    a.vlines(nn[m], 1e-9, np.abs(c[nn][m]), color=col, lw=0.4)
    a.set(yscale="log", ylabel=lab)
    a.axvline(wd / w0, ls=":", lw=0.7, color="k")
ax[0].set(ylim=(1e-4, 1))
ax[1].set(ylim=(1e-8, 1), xlim=(0, 600),
          xlabel="Harmonic number $n$")
f.tight_layout(h_pad=0.3)
save(f, "p6_fs_coeff.pdf")

# partial sums vs real signals (Problem 6)
f, ax = fig(2, 3.0)
ti = np.linspace(-0.05, 0.6, 6001)
ax[0].plot(ti, pulse_in(ti), color="k", lw=1.2, label="Real $x(t)$")
for N, col in ((10, C3), (400, C2)):
    ax[0].plot(ti, partial_sum(Xn, N, ti), color=col, lw=0.6,
               label=f"$N={N}$")
ax[0].set(xlim=(-0.05, 0.6), xlabel="Time (s)",
          ylabel="Voltage (V)")
ax[0].legend(loc="center right", fontsize=6.5)
to = np.linspace(0, 0.04, 4001)
ax[1].plot(to * 1e3, pulse_out(to), color="k", lw=1.2,
           label="Real $y(t)$")
for N, col in ((300, C3), (400, C2)):
    ax[1].plot(to * 1e3, partial_sum(Yn, N, to), color=col, lw=0.6,
               ls="--" if N == 400 else "-", label=f"$N={N}$")
ax[1].set(xlim=(0, 40), xlabel="Time (ms)",
          ylabel=f"Displacement ({um})")
ax[1].legend(loc="lower right", fontsize=6.5, ncol=3)
f.tight_layout(h_pad=0.4)
save(f, "p6_fs_partial.pdf")

# periodic input and output in time from the Fourier series (Problem 6)
tp = np.linspace(0, 2 * T0, 24_001)
def partial_sum_chunked(c, N, t, chunk=3000):
    return np.concatenate([partial_sum(c, N, t[k:k + chunk])
                           for k in range(0, len(t), chunk)])
x_real = pulse_in(np.mod(tp, T0))
y_real = sum(pulse_out(tp - k * T0) for k in range(-6, 3))
x400 = partial_sum_chunked(Xn, 400, tp)
y1000 = partial_sum_chunked(Yn, 1000, tp)
print("periodic: max |y1000 - y_real| =", np.max(np.abs(y1000 - y_real)),
      " max y =", y_real.max(), " min y =", y_real.min())
f, ax = fig(2, 3.0, sharex=True)
ax[0].plot(tp, x_real, color="k", lw=1.2, label="Real $x(t)$")
ax[0].plot(tp, x400, color=C2, lw=0.5, label=r"$\tilde{x}_N(t)$, $N=400$")
ax[0].set(ylabel="Voltage (V)", ylim=(-0.2, 1.25))
ax[0].legend(loc="upper right", fontsize=6.5)
ax[1].plot(tp, y_real, color="k", lw=1.2, label="Real $y(t)$")
ax[1].plot(tp, y1000, color=C1, lw=0.35, label=r"$\tilde{y}_N(t)$, $N=1000$")
ax[1].set(xlim=(0, 2 * T0), xlabel="Time (s)",
          ylabel=f"Displacement ({um})")
ax[1].legend(loc="upper right", fontsize=6.5)
for a in ax:
    for k in range(3):
        a.axvline(k * T0, ls=":", lw=0.6, color="0.4")
f.tight_layout(h_pad=0.3)
save(f, "p6_fs_periodic.pdf")

# truncation error vs number of harmonics (Problem 6)
NN = np.arange(1, 5001)
f, a = fig(h=1.9)
a.loglog(NN, 100 * ex[NN], color=C3, ls="--", label="Input $x_N$")
a.loglog(NN, 100 * ey[NN], color=C1, label="Output $y_N$")
a.text(wd / w0 * 1.08, 30, "$N=315$", fontsize=6.5)
a.axvline(wd / w0, ls=":", lw=0.7, color="k")
a.axhline(5, ls="--", lw=0.6, color=C2)
a.set(xlim=(1, 5000), ylim=(1e-2, 100),
      xlabel="Number of harmonics $N$",
      ylabel="Relative RMS error (%)")
a.legend(loc="lower left", fontsize=6.5)
save(f, "p6_fs_error.pdf")

# Bode plot (Problem 7(b))
wb = np.logspace(0, 4.3, 30_001)
f, ax = fig(2, 2.8, sharex=True)
ax[0].semilogx(wb, 20 * np.log10(np.abs(G(wb))), color=C1)
ax[0].set(ylabel="Magnitude (dB)", ylim=(-70, 40))
ax[1].semilogx(wb, np.degrees(np.angle(G(wb))), color=C1)
ax[1].set(ylabel="Phase (deg)", ylim=(-190, 10),
          yticks=[-180, -135, -90, -45, 0],
          xlabel=r"Angular frequency $\omega$ (rad/s)")
for a in ax:
    a.axvline(wn, ls=":", lw=0.7, color="k")
f.tight_layout(h_pad=0.3)
save(f, "p7_bode.pdf")

# s-plane: poles of G(s) (Problem 8) -- equal axis scaling (revision)
f, a = plt.subplots(figsize=(3.45, 3.25))
a.axvline(0, color="k", lw=0.5)
a.axhline(0, color="k", lw=0.5)
a.plot([-sig, -sig], [wd, -wd], "x", ms=6, mew=1.2, color=C2, label="Poles")
th = np.linspace(0, 2 * np.pi, 400)
a.plot(wn * np.cos(th), wn * np.sin(th), ":", lw=0.6, color="0.4",
       label=r"Circle $|s|=\omega_n$")
a.plot([0, -sig], [0, wd], color=C1, lw=0.6)
a.set(xlim=(-1150, 1150), ylim=(-1150, 1150),
      xlabel=RELAB, ylabel=r"Im$\{s\}$ (rad/s)")
a.set_aspect("equal")
a.grid(True, lw=0.3, alpha=0.5)
# RoC of G(s): Re{s} > -3.57 (revision)
a.axvspan(-sig, 1150, color="#4a7fc1", alpha=0.15, lw=0, zorder=0,
          label=r"RoC: Re$\{s\}>-3.57$")
a.axvline(-sig, color="#4a7fc1", ls="--", lw=0.7)
a.legend(loc="lower left", fontsize=6.5, framealpha=0.9)
save(f, "p8_splane_roc.pdf")

# impulse and step responses in frequency (Problem 9(c))
f, a = fig(h=1.9)
a.loglog(w, np.abs(G(w)), color=C1,
         label=r"Impulse: $|G(j\omega)|$ ($\mu$m/V)")
a.loglog(w, np.abs(G(w) / w), color=C2,
         label=r"Step: $|G(j\omega)/(j\omega)|$ ($\mu$m$\cdot$s/V)")
a.axvline(wd, ls=":", lw=0.7, color="k")
a.set(xlim=(1, 1e4), ylim=(1e-7, 1e2),
      xlabel=WLAB, ylabel="Magnitude")
a.legend(loc="lower left", fontsize=6.5)
save(f, "p9c_freq.pdf")

# pole-zero maps of impulse and step outputs (Problem 9(b))
f, ax = plt.subplots(1, 2, figsize=(3.45, 1.7), sharey=True)
for a, title, origin in ((ax[0], "(a) impulse, $Y=G$", False),
                         (ax[1], "(b) step, $Y=G/s$", True)):
    a.axvline(0, color="k", lw=0.5)
    a.axhline(0, color="k", lw=0.5)
    a.plot([-sig, -sig], [wd, -wd], "x", ms=5, mew=1.1, color=C2)
    if origin:
        a.plot(0, 0, "x", ms=5, mew=1.1, color=C1)
    a.set(xlim=(-8, 3), ylim=(-1150, 1150), title=title,
          xlabel=r"Re$\{s\}$ (s$^{-1}$)")
    a.grid(True, lw=0.3, alpha=0.5)
    # RoC of the output transform (revision): Re{s} > -3.57 or Re{s} > 0
    b = 0.0 if origin else -sig
    a.axvspan(b, 3, color="#4a7fc1", alpha=0.15, lw=0, zorder=0)
    a.axvline(b, color="#4a7fc1", ls="--", lw=0.7)
ax[0].set_ylabel(r"Im$\{s\}$ (rad/s)")
f.tight_layout(w_pad=0.5)
save(f, "p9b_pz_maps_roc.pdf")
