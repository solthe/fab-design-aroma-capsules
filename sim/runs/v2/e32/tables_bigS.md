
## E32d. Robust single capsule vs number of training eaters (K 6; mean over seeds; pass share)

| target | kind | S | train pass | test256 pass [seed range] | test2048 pass | train - test2048 | test256 median loss | nominal loss |
|---|---|---|---|---|---|---|---|---|
| sequential | lossrobust | 8 | 45.8% | 21.5% [17.6-24.6] | 20.3% | +25.5 | 0.065 | 0.054 |
| sequential | lossrobust | 64 | 25.0% | 20.7% [19.1-23.0] | 21.7% | +3.3 | 0.063 | 0.019 |
| sequential | lossrobust | 512 | 19.5% | 19.5% [19.5-19.5] | 19.1% | +0.4 | 0.062 | 0.021 |
| sequential | f2pass | 8 | 37.5% | 21.6% [12.9-26.6] | 20.8% | +16.7 | 0.071 | 0.040 |
| sequential | f2pass | 64 | 30.7% | 21.6% [21.1-22.3] | 22.2% | +8.5 | 0.066 | 0.022 |
| sequential | f2pass | 512 | 25.5% | 26.6% [26.2-27.0] | 20.9% | +4.5 | 0.057 | 0.025 |
| lavender_first | lossrobust | 8 | 45.8% | 17.7% [11.3-22.7] | 16.7% | +29.1 | 0.076 | 0.065 |
| lavender_first | lossrobust | 64 | 28.6% | 23.8% [19.9-29.7] | 20.8% | +7.9 | 0.066 | 0.026 |
| lavender_first | lossrobust | 512 | 25.7% | 27.5% [27.3-27.7] | 22.6% | +3.1 | 0.059 | 0.026 |
| lavender_first | f2pass | 8 | 41.7% | 19.3% [16.8-22.7] | 16.8% | +24.8 | 0.077 | 0.037 |
| lavender_first | f2pass | 64 | 31.2% | 22.0% [18.8-27.3] | 19.9% | +11.4 | 0.073 | 0.021 |
| lavender_first | f2pass | 512 | 26.8% | 27.1% [26.2-28.5] | 21.7% | +5.0 | 0.064 | 0.024 |
| alternating | lossrobust | 8 | 41.7% | 13.2% [0.0-22.7] | 11.0% | +30.6 | 0.101 | 0.093 |
| alternating | lossrobust | 64 | 10.4% | 7.0% [0.8-11.7] | 6.3% | +4.1 | 0.087 | 0.042 |
| alternating | lossrobust | 512 | 9.6% | 11.2% [10.5-11.7] | 8.3% | +1.3 | 0.077 | 0.040 |
| alternating | f2pass | 8 | 33.3% | 8.1% [0.0-15.6] | 7.6% | +25.7 | 0.098 | 0.070 |
| alternating | f2pass | 64 | 13.5% | 7.3% [3.9-9.4] | 9.2% | +4.4 | 0.094 | 0.039 |
| alternating | f2pass | 512 | 7.7% | 6.8% [6.6-7.0] | 5.4% | +2.3 | 0.080 | 0.042 |
