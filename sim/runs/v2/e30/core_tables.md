## E6 on the exact solver: loss vs number of coats (t_min 0.3; best / median / worst of seeds; old = old solver median, old design re-scored exactly)

| K | sequential | lavender_first | burst_then_sustain | alternating |
|---|---|---|---|---|
| 2 | 0.066 / 0.066 / 0.066 (n 10; old 0.076 -> exact 0.066) | 0.056 / 0.056 / 0.056 (n 10; old 0.064 -> exact 0.056) | 0.101 / 0.101 / 0.101 (n 10; old 0.103 -> exact 0.102) | 0.103 / 0.103 / 0.104 (n 10; old 0.107 -> exact 0.103) |
| 3 | 0.037 / 0.037 / 0.040 (n 10; old 0.052 -> exact 0.042) | 0.042 / 0.042 / 0.042 (n 10; old 0.053 -> exact 0.042) | 0.048 / 0.048 / 0.076 (n 10; old 0.051 -> exact 0.051) | 0.044 / 0.045 / 0.052 (n 10; old 0.057 -> exact 0.048) |
| 4 | 0.019 / 0.019 / 0.037 (n 10; old 0.049 -> exact 0.038) | 0.010 / 0.010 / 0.010 (n 10; old 0.019 -> exact 0.023) | 0.035 / 0.035 / 0.035 (n 10; old 0.044 -> exact 0.039) | 0.028 / 0.029 / 0.045 (n 10; old 0.046 -> exact 0.030) |
| 5 | 0.014 / 0.014 / 0.014 (n 10; old 0.029 -> exact 0.018) | 0.009 / 0.010 / 0.010 (n 10; old 0.016 -> exact 0.033) | 0.022 / 0.025 / 0.026 (n 10; old 0.037 -> exact 0.039) | 0.020 / 0.022 / 0.027 (n 10; old 0.038 -> exact 0.023) |
| 6 | 0.013 / 0.014 / 0.014 (n 10; old 0.024 -> exact 0.023) | 0.009 / 0.009 / 0.009 (n 10; old 0.016 -> exact 0.033) | 0.021 / 0.021 / 0.022 (n 10; old 0.036 -> exact 0.035) | 0.015 / 0.022 / 0.023 (n 10; old 0.037 -> exact 0.022) |
| 8 | 0.013 / 0.013 / 0.014 (n 10; old 0.025 -> exact 0.024) | 0.009 / 0.009 / 0.009 (n 10; old 0.016 -> exact 0.033) | 0.020 / 0.021 / 0.021 (n 10; old 0.031 -> exact 0.105) | 0.014 / 0.015 / 0.016 (n 10; old 0.035 -> exact 0.021) |

## E4 on the exact solver: loss vs minimum coat thickness (K 8; 6 at 0.8 mm, 4 at 1.2 mm, as the old E4; best / median)

| t_min (mm) | sequential | lavender_first | burst_then_sustain | alternating |
|---|---|---|---|---|
| 0.1 | 0.013 / 0.013 (old 0.015) | 0.009 / 0.009 (old 0.011) | 0.017 / 0.018 (old 0.019) | 0.013 / 0.014 (old 0.021) |
| 0.2 | 0.013 / 0.013 (old 0.015) | 0.009 / 0.009 (old 0.011) | 0.018 / 0.018 (old 0.020) | 0.014 / 0.015 (old 0.021) |
| 0.3 | 0.013 / 0.013 (old 0.025) | 0.009 / 0.009 (old 0.016) | 0.020 / 0.021 (old 0.031) | 0.014 / 0.015 (old 0.035) |
| 0.5 | 0.020 / 0.020 (old 0.033) | 0.010 / 0.010 (old 0.020) | 0.032 / 0.033 (old 0.045) | 0.015 / 0.015 (old 0.036) |
| 0.8 | 0.047 / 0.047 (old 0.058) | 0.023 / 0.023 (old 0.034) | 0.056 / 0.056 (old 0.065) | 0.033 / 0.033 (old 0.050) |
| 1.2 | 0.072 / 0.072 (old 0.084) | 0.055 / 0.055 (old 0.064) | 0.080 / 0.080 (old 0.089) | 0.046 / 0.046 (old 0.058) |

## Graded doses within a coat (K 5, t_min 0.3): nsub 1 vs 4, best / median

- sequential: uniform 0.0137 / 0.0138, graded 0.0127 / 0.0127
  recipe (10 seeds): seed 8, loss 0.0137, f2 57/75, onsets 1.0/12.7 s, peaks 4/20 s
- lavender_first: uniform 0.0094 / 0.0097, graded 0.0086 / 0.0086
  recipe (10 seeds): seed 7, loss 0.0094, f2 82/60, onsets 14.3/1.0 s, peaks 26/5 s
- burst_then_sustain: uniform 0.0216 / 0.0246, graded 0.0168 / 0.0168
  recipe (10 seeds): seed 2, loss 0.0216, f2 46/89, onsets 1.0/13.6 s, peaks 4/26 s
- alternating: uniform 0.0201 / 0.0216, graded 0.0125 / 0.0126
  recipe (10 seeds): seed 2, loss 0.0201, f2 61/67, onsets 1.0/16.5 s, peaks 6/21 s
