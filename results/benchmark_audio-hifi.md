# Optimiser benchmark: audio-hifi

Architecture dsm, required DR 99.0 dB, budget 60 simulations, 3 seeds, 12 random start-up trials.
Hypervolume in (log10 W, log10 um^2) space, higher is better; mean +- sd over seeds.

| method | HV @15 | HV @30 | HV @60 | feasible | raw-front designs failing fresh dies | best verified power | time/run |
|---|---|---|---|---|---|---|---|
| random | 0.00 +- 0.00 | 0.00 +- 0.00 | 2.74 +- 1.44 | 1.3 | 1/3 | 6138.2 uW | 2s |
| nsga2 | 0.00 +- 0.00 | 0.00 +- 0.00 | 4.76 +- 1.02 | 4.0 | 0/3 | 559.4 uW | 2s |
| tpe | 1.74 +- 2.46 | 6.23 +- 0.15 | 6.70 +- 0.08 | 23.0 | 1/3 | 237.5 uW | 2s |
| botorch | 0.00 +- 0.00 | 4.24 +- 3.00 | 4.24 +- 3.00 | 1.0 | 2/2 | 295.2 uW | 260s |
