# figures for the report: impulse and step response
import os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["STIXGeneral","Times New Roman","DejaVu Serif"],
 "mathtext.fontset":"stix","font.size":8,"axes.linewidth":0.6,"lines.linewidth":0.9,
 "xtick.direction":"in","ytick.direction":"in","savefig.bbox":"tight","savefig.pad_inches":0.02})
K0,sig,wd=0.28,3.57,988.93
A=276.9
out="figures/"
os.makedirs(out, exist_ok=True)
def ax_():
    f,a=plt.subplots(figsize=(3.45,1.75)); a.grid(True,lw=0.3,alpha=0.5); return f,a
t=np.linspace(0,0.05,20001)
f,a=ax_(); a.plot(t*1e3,A*np.exp(-sig*t)*np.sin(wd*t),color="#1f3b73")
a.set_xlim(0,50); a.set_xlabel("Time (ms)"); a.set_ylabel(r"Impulse response ($\mu$m/(V$\cdot$s))")
f.savefig(out+"fig3_impulse.pdf"); plt.close(f)
ys=lambda t:K0*(1-np.exp(-sig*t)*(np.cos(wd*t)+(sig/wd)*np.sin(wd*t)))
f,a=ax_(); a.plot(t*1e3,ys(t),color="#1f3b73",label="Step response")
a.axhline(K0,ls="--",lw=0.7,color="0.4",label=r"Steady state (0.28 $\mu$m)")
a.set_xlim(0,50); a.set_ylim(0,0.6); a.set_xlabel("Time (ms)"); a.set_ylabel(r"Displacement ($\mu$m)")
a.legend(loc="lower right",fontsize=6.5,framealpha=0.9); f.savefig(out+"fig4_step_50ms.pdf"); plt.close(f)
t=np.linspace(0,1.5,300001)
f,a=ax_(); a.plot(t*1e3,ys(t),color="#1f3b73",lw=0.25,rasterized=True,label="Step response")
env=K0*np.exp(-sig*t)
a.plot(t*1e3,K0+env,"--",color="#b0302a",lw=0.8,label=r"Envelope $0.28(1\pm e^{-3.57t})$")
a.plot(t*1e3,K0-env,"--",color="#b0302a",lw=0.8)
a.set_xlim(0,1500); a.set_ylim(0,0.6); a.set_xlabel("Time (ms)"); a.set_ylabel(r"Displacement ($\mu$m)")
a.legend(loc="upper right",fontsize=6.5,framealpha=0.9); f.savefig(out+"fig5_step_1500ms.pdf",dpi=600); plt.close(f)
t=np.linspace(0,0.01,200001); y=ys(t); i=y.argmax(); print("step peak",y[i],t[i]*1e3,"OS%",(y[i]-K0)/K0*100)
g=A*np.exp(-sig*t)*np.sin(wd*t); j=g.argmax(); print("imp peak",g[j],t[j]*1e3)
