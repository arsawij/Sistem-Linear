"""
Impulse and step responses of the multi-layer piezoelectric actuator.
Source: Indrawanto et al., Int. J. Technol. 15(4):1118-1132, 2024.
Model : Eq. (9)-(11), h(t) = 0, math module only.
Units : u [V], y [um], t [s].
"""
import math

# Table 1 of the paper (N/m, kg, N.s/m, um/V)
k_piezo, k_spring = 4.8e6, 1.37e4
m_rod, m_piezo    = 1.032e-2, 3.65e-3
b                 = 1e-1
d                 = 0.28

# Eq. (10): equivalent mass and stiffness
m = m_rod + m_piezo
# series stiffness
k = (k_piezo * k_spring) / (k_piezo + k_spring)

# Eq. (11): coefficients as printed in the paper
# s^2 + a1 s + a0
a1, a0 = 7.14, 9.78e5
# G(0) = d  [um/V]
K0     = 0.28
# = 2.74e5 (rounded in paper)
num    = K0 * a0

# Second-order parameters
# in rad/s
wn    = math.sqrt(a0)
zeta  = a1 / (2.0 * wn)
# = a1/2
sigma = zeta * wn
wd    = wn * math.sqrt(1.0 - zeta**2)

# Analytic responses
def g_imp(t):
    """g_imp(t) = (K0 wn^2 / wd) e^(-sigma t) sin(wd t) 1(t)  [um/(V.s)]"""
    if t < 0: return 0.0
    return (K0 * wn**2 / wd) * math.exp(-sigma * t) * math.sin(wd * t)

def g_step(t, U=1.0):
    """g_step(t) = K0{1 - e^(-sigma t)[cos(wd t)+(sigma/wd) sin(wd t)]} 1(t); times U [V]"""
    if t < 0: return 0.0
    e = math.exp(-sigma * t)
    return U * K0 * (1.0 - e * (math.cos(wd * t) + (sigma / wd) * math.sin(wd * t)))

# Characteristics
Td   = 2 * math.pi / wd
tp   = math.pi / wd
Mp   = math.exp(-sigma * math.pi / wd)
ts2  = 4.0 / sigma
print(f"m = {m:.5e} kg, k = {k:.5e} N/m, k/m = {k/m:.5e}, b/m = {b/m:.4f}")
print(f"num = {num:.5e}")
print(f"wn = {wn:.4f} rad/s, zeta = {zeta:.6f}, sigma = {sigma:.4f} 1/s, wd = {wd:.4f} rad/s")
print(f"Td = {Td*1e3:.4f} ms, tp = {tp*1e3:.4f} ms, fd = {wd/2/math.pi:.2f} Hz")
print(f"Impulse amplitude K0*wn^2/wd = {K0*wn**2/wd:.4f}")
print(f"Impulse 1st peak: t = {math.atan(wd/sigma)/wd*1e3:.4f} ms, "
      f"g = {g_imp(math.atan(wd/sigma)/wd):.4f}")
print(f"Step peak: y = {g_step(tp):.5f} um at {tp*1e3:.4f} ms; overshoot = {Mp*100:.2f} %")
print(f"Envelope 2% settling ~ {ts2:.4f} s, time constant 1/sigma = {1/sigma:.4f} s")
print(f"y(0) = {g_step(0):.3f}, step at 0.1 s = {g_step(0.1):.5f}, at 1 s = {g_step(1.0):.5f}, at 2 s = {g_step(2.0):.5f}")

# Plotting
def svg_plot(fname, f, t_end, n, title, ylabel, ymin, ymax, hline=None, W=640, H=320):
    L, R, T, B = 70, 20, 30, 45
    X = lambda t: L + (t / t_end) * (W - L - R)
    Y = lambda y: H - B - (y - ymin) / (ymax - ymin) * (H - T - B)
    pts = " ".join(f"{X(i*t_end/n):.2f},{Y(f(i*t_end/n)):.2f}" for i in range(n + 1))
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Arial" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="{W/2}" y="18" text-anchor="middle" font-size="14">{title}</text>',
         f'<rect x="{L}" y="{T}" width="{W-L-R}" height="{H-T-B}" fill="none" stroke="black"/>']
    for i in range(6):
        tv = t_end * i / 5; xv = X(tv)
        s.append(f'<line x1="{xv}" y1="{H-B}" x2="{xv}" y2="{H-B+5}" stroke="black"/>')
        s.append(f'<text x="{xv}" y="{H-B+18}" text-anchor="middle">{tv*1e3:.0f}</text>')
        yv = ymin + (ymax - ymin) * i / 5; yp = Y(yv)
        s.append(f'<line x1="{L-5}" y1="{yp}" x2="{L}" y2="{yp}" stroke="black"/>')
        s.append(f'<text x="{L-8}" y="{yp+4}" text-anchor="end">{yv:.3g}</text>')
    if hline is not None:
        s.append(f'<line x1="{L}" y1="{Y(hline)}" x2="{W-R}" y2="{Y(hline)}" stroke="gray" stroke-dasharray="5,4"/>')
    s.append(f'<polyline points="{pts}" fill="none" stroke="#1f4e9c" stroke-width="1.5"/>')
    s.append(f'<text x="{W/2}" y="{H-8}" text-anchor="middle">Time (ms)</text>')
    s.append(f'<text x="16" y="{H/2}" text-anchor="middle" transform="rotate(-90 16 {H/2})">{ylabel}</text></svg>')
    open(fname, "w").write("\n".join(s))

svg_plot("impulse_response.svg", g_imp, 0.05, 2000, "Impulse response g_imp(t)",
         "g_imp (um/(V.s))", -300, 300)
svg_plot("step_response.svg", g_step, 0.05, 2000, "Step response g_step(t), U = 1 V",
         "y (um)", 0, 0.6, hline=K0)
svg_plot("step_response_long.svg", g_step, 1.5, 6000, "Step response, envelope decay (U = 1 V)",
         "y (um)", 0, 0.6, hline=K0)
