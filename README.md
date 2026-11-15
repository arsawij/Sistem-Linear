# Sistem-Linear

Linear system analysis of the multilayer piezoelectric actuator from Indrawanto et al., Int. J. Technol. 15(4):1118-1132, 2024.

Model: G(s) = 2.74e5 / (s^2 + 7.14s + 9.78e5)

## Files

- `piezo_time_response.py`: impulse and step response, writes the SVG plots
- `piezo_figures.py`: same responses as PDF figures for the report

## Run

```
pip install numpy matplotlib
python piezo_time_response.py
python piezo_figures.py
```
