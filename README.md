# Noise and lag of an EMA routing anchor in a toy tree router

A sweep of the EMA decay in a toy depth-4 soft routing tree on synthetic drifting data, showing the root anchor's tracking error against a closed-form noise plus lag model, along with leaf balance.

Inspired by Fu et al., BRANCH-MoE: Balance-Aware Tree Routing for Large Embedding Models (arXiv:2610.06725). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/ema-anchor-noise-lag-6725/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Decay with lowest root error under drift | 0.2 |
| Root anchor RMSE at best decay, drift (score units) | 0.0437 |
| Closed-form root RMSE at best decay, drift | 0.044 |
| Largest relative gap, simulation vs closed form | 0.196 |
| Root anchor RMSE at smallest decay, drift | 0.5164 |
| Root anchor RMSE at decay 1, drift | 0.1016 |
| Least-used leaf mass at best decay (1 = uniform) | 0.854 |
| Least-used leaf mass, smallest decay (1 = uniform) | 0.119 |
| Least-used leaf mass, no anchor, drift (1 = uniform) | 0.082 |
| Least-used leaf mass, no anchor, fixed (1 = uniform) | 0.036 |
| Simulation steps per run | 6000 |
| Inputs per batch | 64 |

- In this toy run with a slowly drifting input mean, the root anchor's tracking error was lowest at a decay of 0.2 (0.0437, with the closed form giving 0.044). It rose to 0.5164 at a decay of 0.005 and to 0.1016 at a decay of 1.
- With a fixed input mean there is no lag to fight, so error grew steadily with decay, from 0.0041 at a decay of 0.005 to 0.1016 at a decay of 1.
- The simulated root error stayed close to the noise plus lag formula across the sweep. The largest relative gap was 0.196, and the biggest gaps showed up in the fixed-mean case at the smallest decays.
- Leaf balance followed the anchor error under drift. The least-used leaf got 0.854 of a uniform share at a decay of 0.2, compared with 0.119 at a decay of 0.005 and 0.082 with no anchor at all.
- With no anchor and a fixed mean, the least-used leaf got only 0.036 of a uniform share. Even the slowest anchor in the sweep raised that to 0.969.

## Limits

- This is a toy illustration on synthetic Gaussian data the code generates, using a frozen depth-4 tree with random linear node maps. It does not use the paper's data, models or training setup, and it does not test the paper's method.
- The results come from one shared batch stream of 6000 steps with batch size 64. They do not average over seeds, so the exact best decay and leaf numbers could shift on another run.
- The closed form covers only the root node, where every input has mass 1. Deeper nodes and the leaf balance panel are simulation only, with no formula to check them against.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
