# Data-converter design guidelines (synthetic team notes)

These notes stand in for a design team's accumulated know-how. They are illustrative, written
for this demo, and not taken from any company.

## Delta-sigma: decimation filter cost grows with OSR
The decimation filter runs at the modulator rate, so its power and area scale roughly with
OSR. Doubling OSR to gain 15 dB (second order) also doubles the clock rate and the filter's
first-stage size. Where die area is tight, prefer a larger sampling capacitor or a higher
OTA gain before raising OSR.

## Delta-sigma: integrator OTA gain
DC gain should be at least about the OSR, or integrator leakage lets quantisation noise into
the band. Gain above about 70 dB needs gain boosting, which costs area and settling margin.

## SAR: sampling switch size and the input driver
A wide sampling switch settles fast but loads the input driver with gate and junction
capacitance and raises charge injection. Switches wider than a few hundred micrometres need
a driver review; consider a bootstrapped switch or a smaller sampling capacitor first.

## SAR: comparator noise in the behavioural model
The behavioural model applies the comparator noise to every bit decision. Real designs often
use a low-noise mode only for the last few decisions, so the model overstates comparator
power for fast, high-resolution SARs.

## SAR: capacitor matching above 12 bits
Uncalibrated binary-weighted arrays above about 12 bits need large unit capacitors for
linearity. Plan for foreground or background mismatch calibration rather than area alone.

## Clock jitter
At high input frequencies the sampling clock, not the ADC, often limits SNR:
SNR_jitter = -20 log10(2 pi f_in sigma_j). Check the clock before sizing anything.
