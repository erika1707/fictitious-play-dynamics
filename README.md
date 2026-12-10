# Fictitious play dynamics

Computational investigation of convergence and payoff performance in discrete-time fictitious play, for MATH60007 (Dynamics of Learning and Iterated Games), Imperial College London.

The experiments cover matching pennies and the generalised Shapley game, including the effect of tie-breaking and initial beliefs.

## Reproducing the results

The report uses Python 3.13.7, NumPy 2.4.2 and Matplotlib 3.10.8. pandas is also required.

```bash
python -m pip install -r requirements.txt
python fictitious_play.py
```

The script runs the validation checks, followed by the matching pennies, classical Shapley and generalised Shapley experiments. It prints numerical results and saves PDF figures in `figures/`. The full experiment suite includes several million rounds and may take some time.

Action indices in the Python code start at zero, whereas the report uses indices starting at one. Random tie-breaking uses specified seeds for reproducibility. The golden mean is represented in floating-point arithmetic; the script includes a tolerance sensitivity check.

ChatGPT assisted with code development, debugging and checking calculations, as acknowledged in the report.
