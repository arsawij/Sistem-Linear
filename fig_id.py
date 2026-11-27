# Run piezo_analysis.py with Indonesian figure labels (output: figures_id/)
import runpy
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.text import Text

TR = [
    ("Time after switch-on (ms)", "Waktu setelah dinyalakan (ms)"),
    ("Time after switch-off (ms)", "Waktu setelah dimatikan (ms)"),
    ("Impulse response", "Respons impuls"),
    ("Step response", "Respons step"),
    ("Steady state", "Keadaan tunak"),
    ("Envelope", "Selubung"),
    ("Displacement", "Perpindahan"),
    ("Displ.", "Perpind."),
    ("Time (ms)", "Waktu (ms)"), ("Time (s)", "Waktu (s)"),
    ("(a) full view", "(a) tampilan penuh"),
    ("(b) near the pole", "(b) dekat pole"),
    ("Zeros", "Zero"), ("Poles", "Pole"),
    ("Angular frequency", "Frekuensi sudut"),
    ("Harmonic number", "Nomor harmonik"),
    ("Voltage (V)", "Tegangan (V)"),
    ("Real $x(t)$", "$x(t)$ asli"), ("Real $y(t)$", "$y(t)$ asli"),
    ("Number of harmonics", "Jumlah harmonik"),
    ("Relative RMS error (%)", "Galat RMS relatif (%)"),
    ("Magnitude (dB)", "Magnitudo (dB)"), ("Phase (deg)", "Fase (derajat)"),
    ("Magnitude", "Magnitudo"),
    ("(a) poles of $G(s)$", "(a) pole $G(s)$"),
    ("(b) poles as $b$ varies", "(b) pole saat $b$ berubah"),
    ("Impulse:", "Impuls:"), ("(a) impulse,", "(a) impuls,"),
]

def tr(s):
    for a, b in TR:
        s = s.replace(a, b)
    return s

orig = Figure.savefig
def savefig(self, fname, *a, **k):
    for t in self.findobj(Text):
        s = t.get_text()
        if s:
            t.set_text(tr(s))
    return orig(self, fname.replace("figures/", "figures_id/"), *a, **k)
Figure.savefig = savefig

import os
os.makedirs("figures_id", exist_ok=True)
runpy.run_path("piezo_analysis.py", run_name="__main__")
