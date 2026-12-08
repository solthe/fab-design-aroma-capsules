| method | sequential | lavender_first | burst_then_sustain | alternating |
|---|---|---|---|---|
| CMA-ES + exact dose QP (ours) | 0.0138 [0.0137–0.0139], pass 10/10 | 0.0097 [0.0094–0.0100], pass 10/10 | 0.0246 [0.0216–0.0265], pass 0/10 | 0.0216 [0.0201–0.0274], pass 10/10 |
| ours, graded doses (4 dose sub-shells per coat = 20 dose regions) | 0.0127 [0.0127–0.0128], pass 10/10 | 0.0086 [0.0086–0.0087], pass 10/10 | 0.0168 [0.0168–0.0169], pass 10/10 | 0.0126 [0.0125–0.0128], pass 10/10 |
| random + QP | 0.0148 [0.0138–0.0160], pass 10/10 | 0.0108 [0.0106–0.0126], pass 10/10 | 0.0279 [0.0232–0.0323], pass 0/10 | 0.0294 [0.0281–0.0334], pass 9/10 |
| Sobol + QP | 0.0154 [0.0145–0.0161], pass 10/10 | 0.0108 [0.0099–0.0136], pass 10/10 | 0.0284 [0.0253–0.0326], pass 0/10 | 0.0295 [0.0277–0.0328], pass 9/10 |
| CMA-ES over doses too, no QP | 0.0140 [0.0139–0.0379] | 0.0104 [0.0100–0.0422] | 0.0344 [0.0218–0.0770] | 0.0436 [0.0277–0.1004] |
| gradient density, PILL-CoDe-style (20 x 0.3 mm shells) | 0.0224 [0.0148–0.0305], pass 10/10 | 0.0113 [0.0108–0.0173], pass 10/10 | 0.0212 [0.0204–0.0240], pass 0/10 | 0.0515 [0.0463–0.1195], pass 0/10 |

Median ratio baseline/ours (one-sided Mann-Whitney p, ours lower):
- sequential: random_bl ×1.07 (p 0.0009); sobol_bl ×1.11 (p 9e-05); cmaes_full ×1.02 (p 0.0001); pillcode ×1.62 (p 9e-05)
- lavender_first: random_bl ×1.11 (p 9e-05); sobol_bl ×1.11 (p 0.0001); cmaes_full ×1.07 (p 9e-05); pillcode ×1.16 (p 9e-05)
- burst_then_sustain: random_bl ×1.14 (p 0.01); sobol_bl ×1.15 (p 0.004); cmaes_full ×1.40 (p 0.04); pillcode ×0.86 (p 1)
- alternating: random_bl ×1.36 (p 9e-05); sobol_bl ×1.36 (p 9e-05); cmaes_full ×2.01 (p 9e-05); pillcode ×2.38 (p 9e-05)

Like-for-like representation (20 dose regions): ours graded vs PILL-CoDe-style, p one-sided:
- sequential: ours graded 0.0127 vs 0.0224 (p 9e-05)
- lavender_first: ours graded 0.0086 vs 0.0113 (p 9e-05)
- burst_then_sustain: ours graded 0.0168 vs 0.0212 (p 9e-05)
- alternating: ours graded 0.0126 vs 0.0515 (p 9e-05)
