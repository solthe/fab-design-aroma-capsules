## E31a: held-out fracture sets (dx 0.1); expected = weighted over P(0..3 cracks) = .25/.35/.25/.15

| target | design | nominal | train exp. | held-out exp. | n=1 | n=2 | n=3 | brittle-only exp. | pass share (exp.) |
|---|---|---|---|---|---|---|---|---|---|
| burst_then_sustain | exact | 0.0210 | 0.0762 | 0.0721 | 0.0534 | 0.0998 | 0.1545 | 0.0661 | 0.00 |
| burst_then_sustain | exact_redosed | 0.0223 | 0.0758 | 0.0710 | 0.0512 | 0.0977 | 0.1536 | 0.0621 | 0.00 |
| burst_then_sustain | robust_s0 | 0.0353 | 0.0516 | 0.0491 | 0.0311 | 0.0568 | 0.1014 | 0.0490 | 0.00 |
| burst_then_sustain | robust_s0_brittle | 0.0297 | 0.1531 | 0.1464 | 0.1025 | 0.2182 | 0.3236 | 0.0297 | 0.00 |
| burst_then_sustain | robust_s1 | 0.0353 | 0.0497 | 0.0481 | 0.0311 | 0.0554 | 0.0971 | 0.0472 | 0.00 |
| alternating | exact | 0.0200 | 0.0746 | 0.0720 | 0.0584 | 0.1030 | 0.1384 | 0.0200 | 0.29 |
| alternating | exact_redosed | 0.0241 | 0.0708 | 0.0687 | 0.0528 | 0.0970 | 0.1330 | 0.0241 | 0.29 |
| alternating | robust_s0 | 0.0315 | 0.0428 | 0.0415 | 0.0349 | 0.0469 | 0.0648 | 0.0416 | 0.60 |
| alternating | robust_s0_brittle | 0.0198 | 0.0735 | 0.0708 | 0.0566 | 0.1017 | 0.1374 | 0.0198 | 0.29 |
| alternating | robust_s1 | 0.0303 | 0.0453 | 0.0440 | 0.0383 | 0.0511 | 0.0684 | 0.0421 | 0.32 |
| sequential | exact | 0.0140 | 0.0166 | 0.0166 | 0.0149 | 0.0179 | 0.0226 | 0.0166 | 1.00 |
| sequential | exact_redosed | 0.0146 | 0.0157 | 0.0157 | 0.0142 | 0.0163 | 0.0203 | 0.0157 | 1.00 |
| sequential | robust_s0 | 0.0146 | 0.0153 | 0.0153 | 0.0140 | 0.0156 | 0.0189 | 0.0152 | 1.00 |
| sequential | robust_s1 | 0.0146 | 0.0157 | 0.0157 | 0.0142 | 0.0162 | 0.0201 | 0.0157 | 1.00 |
| lavender_first | exact | 0.0093 | 0.0471 | 0.0432 | 0.0295 | 0.0619 | 0.1007 | 0.0093 | 0.36 |
| lavender_first | exact_redosed | 0.0170 | 0.0407 | 0.0368 | 0.0212 | 0.0485 | 0.0863 | 0.0170 | 0.62 |
| lavender_first | robust_s0 | 0.0120 | 0.0155 | 0.0152 | 0.0107 | 0.0169 | 0.0283 | 0.0151 | 0.98 |
| lavender_first | robust_s1 | 0.0132 | 0.0146 | 0.0145 | 0.0104 | 0.0151 | 0.0250 | 0.0143 | 1.00 |

## E31a hypotheses

- burst_then_sustain: H1 exact held-out expected / nominal = 3.42x; H2 re-dosing only: +2% expected loss
  - robust_s0: H3 held-out expected 0.0491 = 0.68x exact; nominal 0.0353 (+0.0142); H4 held-out vs train -5%; brittle-only 0.74x exact
    H6 eaters: median expected 0.1325 -> 0.1339; better for 50% of eaters; Wilcoxon p = 7.9e-01; pass share (exp.) 0.13 -> 0.13; nominal pass 0.17 -> 0.14
  - robust_s1: H3 held-out expected 0.0481 = 0.67x exact; nominal 0.0353 (+0.0142); H4 held-out vs train -3%; brittle-only 0.71x exact
    H6 eaters: median expected 0.1325 -> 0.1304; better for 55% of eaters; Wilcoxon p = 5.0e-01; pass share (exp.) 0.13 -> 0.15; nominal pass 0.17 -> 0.16
- alternating: H1 exact held-out expected / nominal = 3.59x; H2 re-dosing only: +5% expected loss
  - robust_s0: H3 held-out expected 0.0415 = 0.58x exact; nominal 0.0315 (+0.0114); H4 held-out vs train -3%; brittle-only 2.07x exact
    H6 eaters: median expected 0.1390 -> 0.1189; better for 52% of eaters; Wilcoxon p = 9.7e-01; pass share (exp.) 0.08 -> 0.07; nominal pass 0.20 -> 0.16
  - robust_s1: H3 held-out expected 0.0440 = 0.61x exact; nominal 0.0303 (+0.0103); H4 held-out vs train -3%; brittle-only 2.10x exact
    H6 eaters: median expected 0.1390 -> 0.1001; better for 75% of eaters; Wilcoxon p = 8.4e-05; pass share (exp.) 0.08 -> 0.04; nominal pass 0.20 -> 0.05
- sequential: H1 exact held-out expected / nominal = 1.18x; H2 re-dosing only: +5% expected loss
  - robust_s0: H3 held-out expected 0.0153 = 0.92x exact; nominal 0.0146 (+0.0006); H4 held-out vs train +0%; brittle-only 0.92x exact
    H6 eaters: median expected 0.0839 -> 0.0595; better for 62% of eaters; Wilcoxon p = 2.8e-03; pass share (exp.) 0.18 -> 0.30; nominal pass 0.17 -> 0.28
  - robust_s1: H3 held-out expected 0.0157 = 0.95x exact; nominal 0.0146 (+0.0006); H4 held-out vs train +0%; brittle-only 0.95x exact
    H6 eaters: median expected 0.0839 -> 0.0868; better for 23% of eaters; Wilcoxon p = 8.9e-09; pass share (exp.) 0.18 -> 0.19; nominal pass 0.17 -> 0.19
- lavender_first: H1 exact held-out expected / nominal = 4.65x; H2 re-dosing only: +15% expected loss
  - robust_s0: H3 held-out expected 0.0152 = 0.35x exact; nominal 0.0120 (+0.0027); H4 held-out vs train -2%; brittle-only 1.63x exact
    H6 eaters: median expected 0.1041 -> 0.0999; better for 52% of eaters; Wilcoxon p = 7.8e-01; pass share (exp.) 0.09 -> 0.14; nominal pass 0.17 -> 0.14
  - robust_s1: H3 held-out expected 0.0145 = 0.34x exact; nominal 0.0132 (+0.0039); H4 held-out vs train -0%; brittle-only 1.54x exact
    H6 eaters: median expected 0.1041 -> 0.0816; better for 64% of eaters; Wilcoxon p = 8.2e-02; pass share (exp.) 0.09 -> 0.24; nominal pass 0.17 -> 0.25

## E31a designs (outside -> core; thickness mm, material, lime / lavender dose)

- burst_then_sustain_s0.json: 0.32 gelatin 1.00/0.00; 0.48 cocoa_butter 0.00/0.00; 1.35 isomalt 0.00/1.00; 3.38 isomalt 0.00/0.00; 0.47 isomalt 0.00/0.00
- burst_then_sustain_s0_brittle.json: 0.37 gelatin 1.00/0.00; 0.38 cocoa_butter 0.00/0.00; 1.42 gelatin 0.00/0.52; 2.06 gelatin 0.00/0.48; 1.77 gelatin 0.00/0.00
- burst_then_sustain_s1.json: 0.31 gelatin 1.00/0.00; 0.48 cocoa_butter 0.00/0.00; 1.30 isomalt 0.00/0.97; 3.42 cocoa_butter 0.00/0.00; 0.49 cocoa_butter 0.00/0.03
- exact optimum (bur_K5_t0.3_n1_s2.json): 0.31 gelatin 1.00/0.00; 0.36 cocoa_butter 0.00/0.00; 1.46 isomalt 0.00/1.00; 3.41 gelatin 0.00/0.00; 0.46 isomalt 0.00/0.00
- alternating_s0.json: 0.49 gelatin 0.45/0.00; 0.45 isomalt 0.00/0.00; 0.45 isomalt 0.00/1.00; 1.45 isomalt 0.55/0.00; 3.17 isomalt 0.00/0.00
- alternating_s0_brittle.json: 0.52 gelatin 0.54/0.00; 1.10 gelatin 0.00/0.04; 0.45 gelatin 0.00/0.96; 0.96 gelatin 0.00/0.00; 2.96 gelatin 0.46/0.00
- alternating_s1.json: 0.46 gelatin 0.45/0.00; 0.84 gelatin 0.00/0.00; 0.47 isomalt 0.00/1.00; 0.94 isomalt 0.45/0.00; 3.30 cocoa_butter 0.09/0.00
- exact optimum (alt_K5_t0.3_n1_s2.json): 0.51 gelatin 0.54/0.00; 1.09 gelatin 0.00/0.04; 0.45 gelatin 0.00/0.96; 0.90 gelatin 0.00/0.00; 3.06 gelatin 0.46/0.00
- sequential_s0.json: 0.32 gelatin 1.00/0.00; 0.36 cocoa_butter 0.00/0.00; 0.32 isomalt 0.00/1.00; 4.36 cocoa_butter 0.00/0.00; 0.65 gelatin 0.00/0.00
- sequential_s1.json: 0.31 gelatin 1.00/0.00; 0.47 isomalt 0.00/0.00; 0.32 isomalt 0.00/1.00; 4.40 isomalt 0.00/0.00; 0.51 gelatin 0.00/0.00
- exact optimum (seq_K5_t0.3_n1_s8.json): 0.34 gelatin 1.00/0.00; 0.44 isomalt 0.00/0.05; 0.38 isomalt 0.00/0.95; 4.34 isomalt 0.00/0.00; 0.51 gelatin 0.00/0.00
- lavender_first_s0.json: 0.49 gelatin 0.00/1.00; 0.57 isomalt 0.00/0.00; 0.49 isomalt 1.00/0.00; 0.49 cocoa_butter 0.00/0.00; 3.97 gelatin 0.00/0.00
- lavender_first_s1.json: 0.43 gelatin 0.00/1.00; 0.48 cocoa_butter 0.00/0.00; 0.44 isomalt 1.00/0.00; 1.81 cocoa_butter 0.00/0.00; 2.85 cocoa_butter 0.00/0.00
- exact optimum (lav_K5_t0.3_n1_s7.json): 0.45 gelatin 0.00/1.00; 0.84 gelatin 0.01/0.00; 0.49 gelatin 0.22/0.00; 0.85 gelatin 0.77/0.00; 3.37 cocoa_butter 0.00/0.00

## E31b: 3D designs (coats + pockets + channels), nominal loss; dx 0.05 re-evaluation with the designs' doses

| design | loss dx 0.1 | loss dx 0.05 | concentric start dx 0.05 | exact K5 | exact best K<=8 | f2 lime / lav | pockets | channels |
|---|---|---|---|---|---|---|---|---|
| alternating_s0.json | 0.0148 | 0.0148 | 0.0199 | 0.0201 | 0.0144 | 69.6 / 65.1 | 26 x r 0.37 @ 3.68 mm gelatin (0.46/0.00) | 18 x r 0.20 to 1.11 mm cocoa_butter (0.00/0.00) |
| alternating_s0_robust.json | 0.0425 | 0.0312 | 0.0199 | 0.0201 | 0.0144 | 55.8 / 55.1 | 26 x r 0.27 @ 2.37 mm isomalt (0.52/0.00) | 8 x r 0.15 to 1.88 mm gelatin (0.00/0.00) |
| alternating_s1.json | 0.0146 | 0.0145 | 0.0199 | 0.0201 | 0.0144 | 71.1 / 65.3 | 14 x r 0.29 @ 3.65 mm gelatin (0.46/0.00) | 6 x r 0.15 to 2.26 mm cocoa_butter (0.00/0.00) |
| alternating_s1_robust.json | 0.0397 | 0.0324 | 0.0199 | 0.0201 | 0.0144 | 55.0 / 61.4 | 6 x r 0.33 @ 1.21 mm gelatin (0.00/1.00) | 0 x r 0.49 to 2.67 mm gelatin (0.08/0.00) |
| alternating_s2.json | 0.0146 | 0.0147 | 0.0199 | 0.0201 | 0.0144 | 70.0 / 65.4 | 26 x r 0.32 @ 3.14 mm gelatin (0.46/0.00) | 6 x r 0.36 to 3.56 mm gelatin (0.00/0.00) |
| burst_then_sustain_s0.json | 0.0205 | 0.0211 | 0.0212 | 0.0216 | 0.0205 | 45.9 / 93.3 | 8 x r 1.19 @ 3.90 mm gelatin (0.00/0.14) | 26 x r 0.87 to 5.99 mm gelatin (0.00/0.00) |
| burst_then_sustain_s0_robust.json | 0.0481 | 0.0490 | 0.0212 | 0.0216 | 0.0205 | 45.8 / 56.2 | 12 x r 0.19 @ 1.79 mm isomalt (0.00/0.21) | 0 x r 1.00 to 3.45 mm gelatin (0.00/0.03) |
| burst_then_sustain_s1.json | 0.0195 | 0.0206 | 0.0212 | 0.0216 | 0.0205 | 46.4 / 83.0 | 26 x r 0.93 @ 2.29 mm gelatin (0.00/0.43) | 12 x r 0.95 to 0.32 mm gelatin (1.00/0.00) |
| burst_then_sustain_s1_robust.json | 0.0502 | 0.0320 | 0.0212 | 0.0216 | 0.0205 | 45.6 / 60.0 | 18 x r 0.69 @ 1.06 mm isomalt (0.00/0.00) | 0 x r 0.62 to 2.11 mm gelatin (0.00/0.02) |
| burst_then_sustain_s2.json | 0.0201 | 0.0217 | 0.0212 | 0.0216 | 0.0205 | 45.9 / 84.3 | 26 x r 1.34 @ 2.33 mm gelatin (0.00/0.64) | 8 x r 0.53 to 0.30 mm gelatin (1.00/0.00) |
| lavender_first_s0.json | 0.0092 | 0.0095 | 0.0091 | 0.0094 | 0.0091 | 83.3 / 58.7 | 14 x r 0.59 @ 2.17 mm gelatin (0.53/0.00) | 8 x r 0.20 to 0.48 mm gelatin (0.00/0.76) |
| lavender_first_s1.json | 0.0092 | 0.0092 | 0.0091 | 0.0094 | 0.0091 | 84.2 / 60.5 | 26 x r 0.64 @ 2.12 mm gelatin (0.63/0.00) | 8 x r 0.54 to 0.43 mm gelatin (0.00/0.60) |
| lavender_first_s2.json | 0.0092 | 0.0092 | 0.0091 | 0.0094 | 0.0091 | 82.9 / 60.1 | 8 x r 0.50 @ 2.08 mm gelatin (0.45/0.00) | 0 x r 0.29 to 1.26 mm gelatin (0.00/0.00) |
| sequential_s0.json | 0.0136 | 0.0139 | 0.0137 | 0.0137 | 0.0134 | 57.9 / 76.7 | 6 x r 0.36 @ 5.43 mm isomalt (0.00/0.00) | 26 x r 0.83 to 0.89 mm gelatin (0.00/0.00) |
| sequential_s1.json | 0.0137 | 0.0135 | 0.0137 | 0.0137 | 0.0134 | 57.7 / 74.7 | 8 x r 0.57 @ 1.11 mm gelatin (0.00/0.49) | 6 x r 0.50 to 1.62 mm gelatin (0.00/0.00) |
| sequential_s2.json | 0.0136 | 0.0143 | 0.0137 | 0.0137 | 0.0134 | 57.8 / 77.7 | 8 x r 0.34 @ 1.60 mm gelatin (0.00/0.44) | 8 x r 0.20 to 1.17 mm gelatin (0.00/0.00) |

Robust 3D designs on the held-out sets (dx 0.1):

- alternating_s0_robust.json: held-out expected 0.0403, nominal 0.0319, brittle-only 0.0406
- alternating_s1_robust.json: held-out expected 0.0530, nominal 0.0319, brittle-only 0.0525
- burst_then_sustain_s0_robust.json: held-out expected 0.0475, nominal 0.0491, brittle-only 0.0469
- burst_then_sustain_s1_robust.json: held-out expected 0.0475, nominal 0.0327, brittle-only 0.0472

## E31c: runs/v2/e31/c/alternating_s0_pa_dx0.1check_w0.4_z0.3/as_built.json

designed 0.0143 -> as-built 0.0143 (gap +0.0000); f2 [66.7, 64.8] -> [66.7, 64.8]; aroma mass as built [1.0, 1.0]; G-code {'inks': 7, 'tool_changes': 87, 'segments': 2774, 'path_mm_per_hemisphere': 3764.8, 'print_min_per_hemisphere': 28.0, 'layers_per_hemisphere': 20}
inks: T0 cocoa_butter region 1 lime 0.00 / lav 0.00 mg/g; T1 gelatin region 0 lime 0.00 / lav 0.00 mg/g; T2 gelatin region 2 lime 0.00 / lav 12.86 mg/g; T3 gelatin region 3 lime 0.00 / lav 0.00 mg/g; T4 gelatin region 4 lime 15.52 / lav 0.00 mg/g; T5 gelatin region 5 lime 0.00 / lav 0.00 mg/g; T6 isomalt region 6 lime 1959.65 / lav 0.00 mg/g

## E31c: runs/v2/e31/c/alternating_s0_w0.4_z0.3_f0_K8_w0.4_z0.3/as_built.json

designed 0.0158 -> as-built 0.0191 (gap +0.0034); f2 [71.1, 64.5] -> [69.9, 65.7]; aroma mass as built [1.0, 1.0]; G-code {'inks': 8, 'tool_changes': 104, 'segments': 3334, 'path_mm_per_hemisphere': 3764.8, 'print_min_per_hemisphere': 32.3, 'layers_per_hemisphere': 20}
inks: T0 cocoa_butter region 1 lime 0.00 / lav 0.00 mg/g; T1 gelatin region 0 lime 3.57 / lav 0.00 mg/g; T2 gelatin region 3 lime 0.00 / lav 15.50 mg/g; T3 gelatin region 4 lime 0.00 / lav 0.00 mg/g; T4 gelatin region 5 lime 24.06 / lav 0.00 mg/g; T5 gelatin region 6 lime 0.00 / lav 0.00 mg/g; T6 gelatin region 7 lime 0.00 / lav 0.00 mg/g; T7 isomalt region 2 lime 0.00 / lav 0.92 mg/g

## E31c: runs/v2/e31/c/alternating_s0_w0.4_z0.3_f0_w0.4_z0.3/as_built.json

designed 0.0210 -> as-built 0.0211 (gap +0.0001); f2 [62.2, 64.6] -> [62.2, 65.8]; aroma mass as built [1.0, 1.0]; G-code {'inks': 5, 'tool_changes': 73, 'segments': 2294, 'path_mm_per_hemisphere': 3764.8, 'print_min_per_hemisphere': 24.5, 'layers_per_hemisphere': 20}
inks: T0 gelatin region 0 lime 3.48 / lav 0.00 mg/g; T1 gelatin region 1 lime 0.00 / lav 0.00 mg/g; T2 gelatin region 2 lime 0.00 / lav 13.27 mg/g; T3 gelatin region 3 lime 0.00 / lav 0.00 mg/g; T4 gelatin region 4 lime 7.37 / lav 0.00 mg/g

## E31c: runs/v2/e31/c/alternating_s0_w0.4_z0.3_f1_w0.4_z0.3/as_built.json

designed 0.0143 -> as-built 0.0204 (gap +0.0060); f2 [66.7, 64.8] -> [65.3, 62.9]; aroma mass as built [1.0, 1.0]; G-code {'inks': 7, 'tool_changes': 87, 'segments': 2774, 'path_mm_per_hemisphere': 3764.8, 'print_min_per_hemisphere': 28.0, 'layers_per_hemisphere': 20}
inks: T0 cocoa_butter region 1 lime 0.00 / lav 0.00 mg/g; T1 gelatin region 0 lime 0.00 / lav 0.00 mg/g; T2 gelatin region 2 lime 0.00 / lav 12.86 mg/g; T3 gelatin region 3 lime 0.00 / lav 0.00 mg/g; T4 gelatin region 4 lime 15.52 / lav 0.00 mg/g; T5 gelatin region 5 lime 0.00 / lav 0.00 mg/g; T6 isomalt region 6 lime 1959.65 / lav 0.00 mg/g

## E31c: runs/v2/e31/c/alternating_s1_w0.2_z0.2/as_built.json

designed 0.0145 -> as-built 0.0184 (gap +0.0039); f2 [71.1, 65.6] -> [63.3, 68.2]; aroma mass as built [0.953, 1.018]; G-code {'inks': 7, 'tool_changes': 142, 'segments': 8550, 'path_mm_per_hemisphere': 11310.4, 'print_min_per_hemisphere': 54.4, 'layers_per_hemisphere': 30}
inks: T0 cocoa_butter region 6 lime 0.00 / lav 0.00 mg/g; T1 gelatin region 0 lime 4.33 / lav 0.00 mg/g; T2 gelatin region 1 lime 0.00 / lav 0.00 mg/g; T3 gelatin region 2 lime 0.00 / lav 0.99 mg/g; T4 gelatin region 3 lime 0.00 / lav 13.67 mg/g; T5 gelatin region 4 lime 0.00 / lav 0.00 mg/g; T6 gelatin region 5 lime 508.95 / lav 0.00 mg/g

## E31c: runs/v2/e31/c/alternating_s1_w0.4_z0.3/as_built.json

designed 0.0145 -> as-built 0.0663 (gap +0.0517); f2 [71.1, 65.6] -> [34.3, 61.5]; aroma mass as built [0.658, 0.996]; G-code {'inks': 6, 'tool_changes': 82, 'segments': 2806, 'path_mm_per_hemisphere': 3764.8, 'print_min_per_hemisphere': 26.8, 'layers_per_hemisphere': 20}
inks: T0 gelatin region 0 lime 4.33 / lav 0.00 mg/g; T1 gelatin region 1 lime 0.00 / lav 0.00 mg/g; T2 gelatin region 2 lime 0.00 / lav 0.99 mg/g; T3 gelatin region 3 lime 0.00 / lav 13.67 mg/g; T4 gelatin region 4 lime 0.00 / lav 0.00 mg/g; T5 gelatin region 5 lime 508.95 / lav 0.00 mg/g

## E31c: runs/v2/e31/c/alternating_s1_w0.4_z0.3_f1_w0.4_z0.3/as_built.json

designed 0.0161 -> as-built 0.0163 (gap +0.0003); f2 [70.5, 65.8] -> [70.9, 66.8]; aroma mass as built [1.0, 1.0]; G-code {'inks': 7, 'tool_changes': 88, 'segments': 2806, 'path_mm_per_hemisphere': 3764.8, 'print_min_per_hemisphere': 28.3, 'layers_per_hemisphere': 20}
inks: T0 gelatin region 0 lime 4.04 / lav 0.00 mg/g; T1 gelatin region 1 lime 0.00 / lav 0.01 mg/g; T2 gelatin region 2 lime 0.00 / lav 0.00 mg/g; T3 gelatin region 3 lime 0.00 / lav 16.06 mg/g; T4 gelatin region 4 lime 0.00 / lav 0.00 mg/g; T5 gelatin region 5 lime 241.55 / lav 0.00 mg/g; T6 isomalt region 6 lime 0.00 / lav 0.00 mg/g

## E31c: runs/v2/e31/c/burst_then_sustain_s0_w0.4_z0.3_f0_K8_w0.4_z0.3/as_built.json

designed 0.0198 -> as-built 0.0241 (gap +0.0043); f2 [46.6, 89.4] -> [46.6, 77.8]; aroma mass as built [1.0, 1.0]; G-code {'inks': 8, 'tool_changes': 99, 'segments': 3162, 'path_mm_per_hemisphere': 3764.8, 'print_min_per_hemisphere': 31.0, 'layers_per_hemisphere': 20}
inks: T0 cocoa_butter region 1 lime 0.00 / lav 0.00 mg/g; T1 cocoa_butter region 6 lime 0.00 / lav 0.00 mg/g; T2 gelatin region 0 lime 12.25 / lav 0.00 mg/g; T3 gelatin region 2 lime 0.00 / lav 0.08 mg/g; T4 gelatin region 3 lime 0.00 / lav 2.65 mg/g; T5 gelatin region 4 lime 0.00 / lav 4.94 mg/g; T6 gelatin region 5 lime 0.00 / lav 10.98 mg/g; T7 gelatin region 7 lime 0.00 / lav 0.00 mg/g

## E31c: runs/v2/e31/c/burst_then_sustain_s0_w0.4_z0.3_f0_w0.4_z0.3/as_built.json

designed 0.0227 -> as-built 0.0274 (gap +0.0048); f2 [46.4, 87.5] -> [46.5, 71.2]; aroma mass as built [1.0, 1.0]; G-code {'inks': 5, 'tool_changes': 69, 'segments': 2374, 'path_mm_per_hemisphere': 3764.8, 'print_min_per_hemisphere': 23.5, 'layers_per_hemisphere': 20}
inks: T0 cocoa_butter region 1 lime 0.00 / lav 0.00 mg/g; T1 gelatin region 0 lime 11.94 / lav 0.00 mg/g; T2 gelatin region 3 lime 0.00 / lav 0.00 mg/g; T3 gelatin region 4 lime 0.00 / lav 0.00 mg/g; T4 isomalt region 2 lime 0.00 / lav 3.71 mg/g

## E31c: runs/v2/e31/c/burst_then_sustain_s0_w0.4_z0.3_f1_w0.4_z0.3/as_built.json

designed 0.0207 -> as-built 0.0224 (gap +0.0018); f2 [46.5, 89.9] -> [46.5, 83.0]; aroma mass as built [1.0, 1.0]; G-code {'inks': 6, 'tool_changes': 88, 'segments': 2802, 'path_mm_per_hemisphere': 3764.8, 'print_min_per_hemisphere': 28.3, 'layers_per_hemisphere': 20}
inks: T0 cocoa_butter region 1 lime 0.00 / lav 0.00 mg/g; T1 gelatin region 0 lime 13.66 / lav 0.00 mg/g; T2 gelatin region 3 lime 0.00 / lav 11.64 mg/g; T3 gelatin region 5 lime 0.00 / lav 0.00 mg/g; T4 gelatin region 6 lime 0.00 / lav 0.00 mg/g; T5 isomalt region 2 lime 0.00 / lav 3.15 mg/g

## E31c: runs/v2/e31/c/burst_then_sustain_s1_w0.4_z0.3_f1_w0.4_z0.3/as_built.json

designed 0.0204 -> as-built 0.0227 (gap +0.0023); f2 [46.5, 90.5] -> [46.6, 82.2]; aroma mass as built [1.0, 1.0]; G-code {'inks': 7, 'tool_changes': 99, 'segments': 2954, 'path_mm_per_hemisphere': 3764.8, 'print_min_per_hemisphere': 31.0, 'layers_per_hemisphere': 20}
inks: T0 cocoa_butter region 1 lime 0.00 / lav 0.00 mg/g; T1 gelatin region 0 lime 12.94 / lav 0.00 mg/g; T2 gelatin region 3 lime 0.00 / lav 0.00 mg/g; T3 gelatin region 5 lime 0.00 / lav 5.24 mg/g; T4 gelatin region 6 lime 0.00 / lav 0.00 mg/g; T5 isomalt region 2 lime 0.00 / lav 3.31 mg/g; T6 isomalt region 4 lime 0.00 / lav 0.00 mg/g
