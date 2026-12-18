# Optimiser benchmark: iot-vibration

Architecture sar, required DR 65.0 dB, budget 60 simulations, 3 seeds, 12 random start-up trials.
Hypervolume in (log10 W, log10 um^2) space, higher is better; mean +- sd over seeds.

| method | HV @15 | HV @30 | HV @60 | feasible | raw-front designs failing fresh dies | best verified power | time/run |
|---|---|---|---|---|---|---|---|
| random | 9.64 +- 2.24 | 10.50 +- 1.26 | 11.34 +- 0.68 | 28.0 | 1/8 | 1.4 uW | 1s |
| nsga2 | 9.65 +- 2.24 | 11.08 +- 1.17 | 11.55 +- 1.46 | 42.0 | 2/3 | 1.4 uW | 1s |
| tpe | 9.28 +- 2.26 | 12.36 +- 0.07 | 12.65 +- 0.17 | 37.3 | 10/11 | 1.4 uW | 1s |
| botorch | 10.60 +- 2.69 | 12.99 +- 0.61 | 13.12 +- 0.70 | 18.0 | 8/9 | 0.9 uW | 224s |
