## Analytic spheres (3D): max |released fraction - exact| over 0-60 s

| case | dx 0.2 | dx 0.1 | dx 0.05 | dx 0.025 |
|---|---|---|---|---|
| gelatin_nobite | 0.0070 | 0.0035 | 0.0017 | 0.0009 |
| gelatin_bite | 0.0070 | 0.0035 | 0.0017 | 0.0009 |
| gelatin_over_cocoa_bite | 0.0095 | 0.0057 | 0.0027 | 0.0014 |

Octant vs full domain (dx 0.2): max relative curve difference 2.8e-07.

## Buried lime layer (1.25-1.75 mm deep, all gelatin, literature bite): t10 / t50 error (s) and max release error

| solver | dx | t10 err (s) | t50 err (s) | max err |
|---|---|---|---|---|
| 3D | 0.2 | -0.26 | -0.16 | 0.074 |
| 3D | 0.1 | -0.08 | -0.09 | 0.037 |
| 3D | 0.05 | -0.05 | -0.06 | 0.020 |
| 3D | 0.025 | -0.02 | -0.03 | 0.010 |
| 2D aroma_sim | 0.15 | -3.10 | +0.11 | 0.296 |
| 2D aroma_sim | 0.1 | -2.32 | +0.10 | 0.258 |
| 2D aroma_sim | 0.05 | -1.43 | +0.04 | 0.191 |
| 2D aroma_sim | 0.025 | -0.81 | +0.02 | 0.136 |
| 2D aroma_sim | 0.0125 | -0.43 | +0.02 | 0.097 |

Exact: t10 = 13.55 s, t50 = 15.46 s.

## Grid convergence of 3D losses (5-coat recipes)

| design | dx 0.2 | dx 0.15 | dx 0.1 | dx 0.075 | dx 0.05 | dx 0.035 | dx 0.025 | wall at finest (s) |
|---|---|---|---|---|---|---|---|---|
| sequential/recipe_K5 | 0.0218 | 0.0221 | 0.0220 | 0.0220 | 0.0220 | 0.0220 | 0.0220 | 3.1 |
| lavender_first/recipe_K5 | 0.0314 | 0.0319 | 0.0329 | 0.0332 | 0.0335 | 0.0334 | 0.0333 | 3.6 |
| burst_then_sustain/recipe_K5 | 0.0400 | 0.0397 | 0.0395 | 0.0393 | 0.0393 | 0.0392 | 0.0392 | 3.1 |
| alternating/recipe_K5 | 0.0243 | 0.0242 | 0.0239 | 0.0237 | 0.0235 | 0.0234 | 0.0234 | 3.1 |

Max |loss(dx) - loss(finest)| over all 24 designs, and runtime per forward run (octant, GPU shared with 14 BO jobs):

| dx (mm) | voxels (octant) | max |dloss| | max |d onset| (s) | max |d f2| | median wall (s) |
|---|---|---|---|---|---|
| 0.2 | 32,768 | 0.0019 | 0.82 | 3.5 | 0.08 |
| 0.15 | 74,088 | 0.0014 | 0.50 | 2.4 | 0.11 |
| 0.1 | 238,328 | 0.0006 | 0.26 | 1.3 | 0.11 |
| 0.075 | 551,368 | 0.0005 | 0.18 | 0.9 | 0.16 |
| 0.05 | 1,815,848 | 0.0002 | 0.05 | 0.5 | 0.41 |
| 0.035 | 5,268,024 | 0.0001 | 0.02 | 0.2 | 1.34 |
| 0.025 | 14,172,488 | 0.0000 | 0.00 | 0.0 | 3.14 |

## 3D (finest) vs 2D on the same concentric designs: max / median |dloss| over 24 designs, max |d onset|, max |d f2|

| 2D reference | max |dloss| | median |dloss| | max |d onset| (s) | max |d f2| |
|---|---|---|---|---|
| aroma_sim dx 0.15 | 0.0194 | 0.0088 | 6.18 | 11.9 |
| aroma_sim dx 0.1 | 0.0207 | 0.0063 | 4.78 | 10.6 |
| aroma_sim dx 0.05 | 0.0206 | 0.0056 | 3.06 | 14.6 |
| aroma_sim dx 0.025 | 0.0167 | 0.0029 | 1.90 | 10.2 |
| aroma_sim dx 0.0125 | 0.0117 | 0.0019 | 1.09 | 5.8 |
| 2D eikonal (indep) h 0.1 | 0.0026 | 0.0003 | 0.47 | 3.4 |
| 2D eikonal (indep) h 0.05 | 0.0014 | 0.0003 | 0.19 | 2.9 |

3D resolution needed to agree with the converged references (independent 2D eikonal, h 0.05) within 0.003 loss:

- 3D dx 0.2: max |dloss| vs eikonal h 0.05 = 0.0022
- 3D dx 0.15: max |dloss| vs eikonal h 0.05 = 0.0012
- 3D dx 0.1: max |dloss| vs eikonal h 0.05 = 0.0010
- 3D dx 0.075: max |dloss| vs eikonal h 0.05 = 0.0013
- 3D dx 0.05: max |dloss| vs eikonal h 0.05 = 0.0016
- 3D dx 0.035: max |dloss| vs eikonal h 0.05 = 0.0015
- 3D dx 0.025: max |dloss| vs eikonal h 0.05 = 0.0014

## Per design (loss / lime f2 / lavender f2 / onsets)

| design | 2D aroma_sim dx 0.15 | 2D aroma_sim finest | 2D eikonal h 0.05 | 3D dx 0.1 | 3D finest |
|---|---|---|---|---|---|
| sequential/recipe_K5 | 0.0268 / 50 / 64 / 1.0, 9.4 | 0.0185 / 54 / 74 / 1.0, 13.4 | 0.0220 / 54 / 71 / 1.0, 14.3 | 0.0220 / 56 / 72 / 1.0, 14.2 | 0.0220 / 55 / 71 / 1.0, 14.3 |
| lavender_first/recipe_K5 | 0.0160 / 70 / 59 / 13.1, 1.0 | 0.0216 / 72 / 61 / 18.2, 1.0 | 0.0319 / 66 / 61 / 19.3, 1.0 | 0.0329 / 67 / 62 / 19.1, 1.0 | 0.0333 / 67 / 62 / 19.3, 1.0 |
| burst_then_sustain/recipe_K5 | 0.0366 / 42 / 77 / 1.0, 11.5 | 0.0366 / 45 / 76 / 1.0, 16.1 | 0.0395 / 45 / 75 / 1.0, 17.0 | 0.0395 / 46 / 74 / 1.0, 16.8 | 0.0392 / 46 / 74 / 1.0, 17.1 |
| alternating/recipe_K5 | 0.0380 / 56 / 55 / 1.0, 10.7 | 0.0232 / 60 / 66 / 1.0, 15.0 | 0.0231 / 60 / 66 / 1.0, 15.8 | 0.0239 / 62 / 65 / 1.0, 15.5 | 0.0234 / 61 / 66 / 1.0, 15.6 |
| sequential/cmaes_bl_s0 | 0.0333 / 46 / 64 / 1.0, 9.2 | 0.0224 / 49 / 76 / 1.0, 12.9 | 0.0238 / 49 / 74 / 1.0, 13.5 | 0.0237 / 50 / 76 / 1.0, 13.3 | 0.0236 / 50 / 76 / 1.0, 13.4 |
| sequential/cmaes_bl_s1 | 0.0333 / 46 / 64 / 1.0, 9.2 | 0.0225 / 49 / 76 / 1.0, 12.9 | 0.0238 / 49 / 74 / 1.0, 13.5 | 0.0236 / 50 / 76 / 1.0, 13.3 | 0.0236 / 50 / 76 / 1.0, 13.4 |
| sequential/cmaes_bl_s2 | 0.0333 / 46 / 64 / 1.0, 9.2 | 0.0226 / 49 / 76 / 1.0, 12.9 | 0.0240 / 49 / 74 / 1.0, 13.5 | 0.0237 / 50 / 76 / 1.0, 13.3 | 0.0237 / 50 / 76 / 1.0, 13.4 |
| sequential/cmaes_bl_s3 | 0.0333 / 46 / 64 / 1.0, 9.2 | 0.0224 / 49 / 76 / 1.0, 12.9 | 0.0238 / 49 / 74 / 1.0, 13.5 | 0.0238 / 50 / 76 / 1.0, 13.3 | 0.0236 / 50 / 76 / 1.0, 13.4 |
| sequential/cmaes_bl_s4 | 0.0333 / 46 / 64 / 1.0, 9.2 | 0.0227 / 49 / 76 / 1.0, 12.9 | 0.0241 / 49 / 74 / 1.0, 13.5 | 0.0238 / 50 / 76 / 1.0, 13.3 | 0.0238 / 50 / 76 / 1.0, 13.4 |
| lavender_first/cmaes_bl_s0 | 0.0198 / 70 / 53 / 12.9, 1.0 | 0.0170 / 76 / 57 / 17.5, 1.0 | 0.0219 / 72 / 57 / 18.4, 1.0 | 0.0224 / 72 / 58 / 18.3, 1.0 | 0.0224 / 72 / 58 / 18.4, 1.0 |
| lavender_first/cmaes_bl_s1 | 0.0221 / 64 / 53 / 12.6, 1.0 | 0.0129 / 73 / 57 / 17.3, 1.0 | 0.0147 / 71 / 57 / 18.3, 1.0 | 0.0139 / 75 / 58 / 18.2, 1.0 | 0.0140 / 74 / 58 / 18.3, 1.0 |
| lavender_first/cmaes_bl_s2 | 0.0198 / 70 / 53 / 12.9, 1.0 | 0.0170 / 76 / 57 / 17.5, 1.0 | 0.0219 / 72 / 57 / 18.4, 1.0 | 0.0224 / 72 / 58 / 18.3, 1.0 | 0.0224 / 72 / 58 / 18.4, 1.0 |
| lavender_first/cmaes_bl_s3 | 0.0198 / 69 / 53 / 12.9, 1.0 | 0.0169 / 76 / 57 / 17.5, 1.0 | 0.0218 / 72 / 57 / 18.4, 1.0 | 0.0222 / 73 / 58 / 18.3, 1.0 | 0.0221 / 72 / 58 / 18.4, 1.0 |
| lavender_first/cmaes_bl_s4 | 0.0198 / 70 / 53 / 12.9, 1.0 | 0.0170 / 76 / 57 / 17.5, 1.0 | 0.0219 / 72 / 57 / 18.4, 1.0 | 0.0224 / 72 / 58 / 18.3, 1.0 | 0.0224 / 72 / 58 / 18.4, 1.0 |
| burst_then_sustain/cmaes_bl_s0 | 0.0467 / 38 / 78 / 1.0, 11.1 | 0.0433 / 40 / 78 / 1.0, 15.3 | 0.0490 / 39 / 77 / 1.0, 16.2 | 0.0493 / 40 / 78 / 1.0, 16.0 | 0.0488 / 40 / 77 / 1.0, 16.2 |
| burst_then_sustain/cmaes_bl_s1 | 0.0468 / 38 / 77 / 1.0, 11.1 | 0.0415 / 40 / 80 / 1.0, 15.2 | 0.0465 / 39 / 79 / 1.0, 16.1 | 0.0463 / 40 / 79 / 1.0, 16.0 | 0.0463 / 40 / 79 / 1.0, 16.1 |
| burst_then_sustain/cmaes_bl_s2 | 0.0451 / 38 / 78 / 1.0, 11.4 | 0.0375 / 39 / 86 / 1.0, 14.6 | 0.0407 / 39 / 83 / 1.0, 15.3 | 0.0404 / 40 / 87 / 1.0, 15.1 | 0.0400 / 40 / 86 / 1.0, 15.2 |
| burst_then_sustain/cmaes_bl_s3 | 0.0467 / 38 / 78 / 1.0, 11.1 | 0.0432 / 40 / 79 / 1.0, 15.3 | 0.0487 / 40 / 77 / 1.0, 16.1 | 0.0492 / 40 / 78 / 1.0, 16.0 | 0.0487 / 40 / 77 / 1.0, 16.2 |
| burst_then_sustain/cmaes_bl_s4 | 0.0467 / 38 / 78 / 1.0, 11.1 | 0.0432 / 40 / 79 / 1.0, 15.3 | 0.0487 / 40 / 77 / 1.0, 16.1 | 0.0492 / 40 / 78 / 1.0, 16.0 | 0.0487 / 40 / 77 / 1.0, 16.2 |
| alternating/cmaes_bl_s0 | 0.0386 / 56 / 55 / 1.0, 10.7 | 0.0225 / 60 / 66 / 1.0, 14.8 | 0.0219 / 61 / 67 / 1.0, 15.5 | 0.0224 / 62 / 66 / 1.0, 15.4 | 0.0221 / 62 / 67 / 1.0, 15.4 |
| alternating/cmaes_bl_s1 | 0.0371 / 58 / 55 / 1.0, 10.4 | 0.0190 / 67 / 65 / 1.0, 14.4 | 0.0178 / 68 / 66 / 1.0, 15.2 | 0.0185 / 70 / 66 / 1.0, 15.0 | 0.0180 / 70 / 66 / 1.0, 15.1 |
| alternating/cmaes_bl_s2 | 0.0386 / 56 / 55 / 1.0, 10.7 | 0.0226 / 60 / 66 / 1.0, 14.8 | 0.0219 / 61 / 67 / 1.0, 15.5 | 0.0225 / 62 / 66 / 1.0, 15.4 | 0.0222 / 62 / 67 / 1.0, 15.4 |
| alternating/cmaes_bl_s3 | 0.0371 / 58 / 55 / 1.0, 10.4 | 0.0191 / 68 / 65 / 1.0, 14.4 | 0.0179 / 68 / 66 / 1.0, 15.2 | 0.0188 / 70 / 66 / 1.0, 15.0 | 0.0182 / 70 / 66 / 1.0, 15.1 |
| alternating/cmaes_bl_s4 | 0.0372 / 58 / 55 / 1.0, 10.4 | 0.0188 / 68 / 65 / 1.0, 14.4 | 0.0176 / 68 / 66 / 1.0, 15.3 | 0.0185 / 70 / 66 / 1.0, 15.1 | 0.0179 / 70 / 66 / 1.0, 15.2 |

## Fracture demo (3D dx 0.05): loss, f2 (lime/lav), onsets; re-dosed loss

| target | design | scenario | loss | f2 lime / lav | onset lime / lav (s) | max dev vs intact (lime / lav, at s) | re-dosed loss | re-dosed f2 |
|---|---|---|---|---|---|---|---|---|
| sequential | recipe_K5 | intact | 0.0220 | 56 / 71 | 1.0 / 14.3 | 0.00 / 0.00 (t 1 / 1) | 0.0205 | 56 / 73 |
| sequential | recipe_K5 | half | 0.0231 | 56 / 64 | 1.0 / 6.4 | 0.00 / 0.19 (t 4 / 18) | 0.0228 | 56 / 65 |
| sequential | recipe_K5 | quarter | 0.0355 | 56 / 51 | 1.0 / 4.2 | 0.00 / 0.35 (t 4 / 18) | 0.0337 | 56 / 53 |
| sequential | recipe_K5 | octant | 0.0542 | 56 / 43 | 1.0 / 3.6 | 0.01 / 0.48 (t 4 / 18) | 0.0453 | 56 / 49 |
| sequential | recipe_K5 | offcentre | 0.0226 | 56 / 65 | 1.0 / 6.5 | 0.00 / 0.17 (t 4 / 18) | 0.0224 | 56 / 66 |
| lavender_first | recipe_K5 | intact | 0.0335 | 67 / 62 | 19.2 / 1.0 | 0.00 / 0.00 (t 1 / 1) | 0.0246 | 65 / 62 |
| lavender_first | recipe_K5 | half | 0.0342 | 51 / 62 | 5.6 / 1.0 | 0.30 / 0.00 (t 22 / 4) | 0.0304 | 55 / 62 |
| lavender_first | recipe_K5 | quarter | 0.0755 | 37 / 62 | 3.7 / 1.0 | 0.54 / 0.00 (t 22 / 4) | 0.0560 | 45 / 62 |
| lavender_first | recipe_K5 | octant | 0.1287 | 31 / 62 | 3.4 / 1.0 | 0.71 / 0.00 (t 22 / 4) | 0.0832 | 38 / 62 |
| lavender_first | recipe_K5 | offcentre | 0.0318 | 54 / 62 | 5.8 / 1.0 | 0.28 / 0.00 (t 22 / 4) | 0.0289 | 56 / 62 |
| burst_then_sustain | recipe_K5 | intact | 0.0393 | 46 / 74 | 1.0 / 17.0 | 0.00 / 0.00 (t 1 / 1) | 0.0328 | 46 / 77 |
| burst_then_sustain | recipe_K5 | half | 0.1358 | 46 / 37 | 1.0 / 4.1 | 0.00 / 0.52 (t 4 / 16) | 0.1358 | 46 / 37 |
| burst_then_sustain | recipe_K5 | quarter | 0.2871 | 46 / 28 | 1.0 / 3.6 | 0.00 / 0.88 (t 4 / 15) | 0.2871 | 46 / 28 |
| burst_then_sustain | recipe_K5 | octant | 0.4231 | 46 / 24 | 1.0 / 3.4 | 0.00 / 1.13 (t 4 / 12) | 0.4162 | 46 / 25 |
| burst_then_sustain | recipe_K5 | offcentre | 0.1038 | 46 / 41 | 1.0 / 4.0 | 0.00 / 0.49 (t 4 / 16) | 0.0480 | 46 / 58 |
| alternating | recipe_K5 | intact | 0.0235 | 62 / 66 | 1.0 / 15.6 | 0.00 / 0.00 (t 1 / 1) | 0.0235 | 61 / 66 |
| alternating | recipe_K5 | half | 0.0991 | 31 / 51 | 1.0 / 5.7 | 0.36 / 0.24 (t 39 / 20) | 0.0845 | 35 / 52 |
| alternating | recipe_K5 | quarter | 0.1441 | 27 / 41 | 1.0 / 3.9 | 0.43 / 0.43 (t 11 / 20) | 0.1254 | 31 / 41 |
| alternating | recipe_K5 | octant | 0.1787 | 26 / 35 | 1.0 / 3.5 | 0.53 / 0.58 (t 9 / 20) | 0.1644 | 29 / 35 |
| alternating | recipe_K5 | offcentre | 0.0623 | 39 / 51 | 1.0 / 5.8 | 0.23 / 0.24 (t 43 / 20) | 0.0550 | 44 / 52 |
| sequential | cmaes_bl_s1 | intact | 0.0237 | 50 / 76 | 1.0 / 13.4 | 0.00 / 0.00 (t 1 / 1) | 0.0232 | 50 / 74 |
| sequential | cmaes_bl_s1 | half | 0.0277 | 50 / 62 | 1.0 / 6.0 | 0.01 / 0.18 (t 4 / 18) | 0.0270 | 50 / 63 |
| sequential | cmaes_bl_s1 | quarter | 0.0417 | 50 / 50 | 1.0 / 4.1 | 0.02 / 0.33 (t 4 / 18) | 0.0417 | 50 / 50 |
| sequential | cmaes_bl_s1 | octant | 0.0609 | 50 / 43 | 1.0 / 3.6 | 0.03 / 0.46 (t 4 / 18) | 0.0609 | 50 / 43 |
| sequential | cmaes_bl_s1 | offcentre | 0.0277 | 50 / 62 | 1.0 / 6.0 | 0.01 / 0.18 (t 4 / 18) | 0.0274 | 50 / 63 |
| lavender_first | cmaes_bl_s4 | intact | 0.0225 | 72 / 58 | 18.3 / 1.0 | 0.00 / 0.00 (t 1 / 1) | 0.0117 | 78 / 58 |
| lavender_first | cmaes_bl_s4 | half | 0.0319 | 50 / 58 | 5.0 / 1.0 | 0.32 / 0.01 (t 23 / 4) | 0.0260 | 53 / 58 |
| lavender_first | cmaes_bl_s4 | quarter | 0.0771 | 37 / 58 | 3.7 / 1.0 | 0.56 / 0.02 (t 23 / 4) | 0.0701 | 39 / 58 |
| lavender_first | cmaes_bl_s4 | octant | 0.1306 | 30 / 59 | 3.4 / 1.0 | 0.73 / 0.03 (t 23 / 4) | 0.1104 | 33 / 59 |
| lavender_first | cmaes_bl_s4 | offcentre | 0.0307 | 51 / 58 | 5.1 / 1.0 | 0.31 / 0.01 (t 23 / 4) | 0.0235 | 55 / 58 |
| burst_then_sustain | cmaes_bl_s2 | intact | 0.0401 | 40 / 86 | 1.0 / 15.1 | 0.00 / 0.00 (t 1 / 1) | 0.0381 | 40 / 87 |
| burst_then_sustain | cmaes_bl_s2 | half | 0.1906 | 40 / 33 | 1.0 / 3.9 | 0.01 / 0.82 (t 4 / 38) | 0.1739 | 40 / 35 |
| burst_then_sustain | cmaes_bl_s2 | quarter | 0.3880 | 40 / 25 | 1.0 / 3.5 | 0.02 / 1.04 (t 4 / 14) | 0.3480 | 40 / 26 |
| burst_then_sustain | cmaes_bl_s2 | octant | 0.5293 | 40 / 22 | 1.0 / 3.4 | 0.03 / 1.32 (t 4 / 11) | 0.4770 | 40 / 23 |
| burst_then_sustain | cmaes_bl_s2 | offcentre | 0.1253 | 40 / 39 | 1.0 / 3.7 | 0.01 / 0.61 (t 4 / 39) | 0.0597 | 40 / 60 |
| alternating | cmaes_bl_s3 | intact | 0.0183 | 70 / 66 | 1.0 / 15.1 | 0.00 / 0.00 (t 1 / 1) | 0.0181 | 70 / 66 |
| alternating | cmaes_bl_s3 | half | 0.0989 | 31 / 51 | 1.0 / 5.4 | 0.85 / 0.23 (t 39 / 21) | 0.0851 | 35 / 51 |
| alternating | cmaes_bl_s3 | quarter | 0.1449 | 28 / 41 | 1.0 / 3.9 | 0.87 / 0.42 (t 39 / 21) | 0.1292 | 31 / 41 |
| alternating | cmaes_bl_s3 | octant | 0.1794 | 27 / 35 | 1.0 / 3.5 | 0.88 / 0.57 (t 39 / 21) | 0.1662 | 29 / 35 |
| alternating | cmaes_bl_s3 | offcentre | 0.0599 | 40 / 51 | 1.0 / 5.4 | 0.59 / 0.23 (t 40 / 21) | 0.0513 | 46 / 52 |

2D aroma_sim (dx 0.15) on the same designs: sequential recipe_K5 0.0268; lavender_first recipe_K5 0.0160; burst_then_sustain recipe_K5 0.0366; alternating recipe_K5 0.0380; sequential cmaes_bl_s1 0.0333; lavender_first cmaes_bl_s4 0.0198; burst_then_sustain cmaes_bl_s2 0.0451; alternating cmaes_bl_s3 0.0371
