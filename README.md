# Sistem-Linear

Linear system analysis of the multilayer piezoelectric actuator from Indrawanto et al., Int. J. Technol. 15(4):1118-1132, 2024 (Group 10, RK-A1).

Model: G(s) = 2.74e5 / (s^2 + 7.14s + 9.78e5)

## Files

- `piezo_analysis.py`: final report, Problems 5-9 (rectangular pulse, Fourier series, transfer function, s-plane, impulse and step in t, s and jw). Prints the numbers used in the report and writes all figures to `figures/`
- `fig_id.py`: same figures with Indonesian labels, written to `figures_id/`
- `piezo_time_response.py`: progress report, impulse and step response as SVG plots
- `piezo_figures.py`: progress report figures (PDF)
- `Group10_Piezoelectric_Actuator.ipynb`: notebook version of `piezo_analysis.py`, also on Google Colab: https://colab.research.google.com/drive/1yzW8UEfClGyNfasKJwWAdmZ9UixIs7O9

## Run

```
pip install -r requirements.txt
python piezo_analysis.py
python fig_id.py
```
