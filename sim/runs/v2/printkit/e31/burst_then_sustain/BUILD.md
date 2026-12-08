# E31 design (non-concentric): burst then sustain

Source: `sim/runs/v2/e31/b/burst_then_sustain_s1.json` (best of the E31b seeds, loss 0.0195). This design has pockets/channels, so it cannot
be built by casting concentric coats: it is made by multi-material extrusion printing (`sim/e31c_fab.py` writes the
G-code; two hemispheres printed flat side down, then joined). Here only a 4x cut-away display model is provided
(`burst_then_sustain_e31_cutaway_x4.3mf`, bodies also as STL).

| body | material | volume mm^3 | mass mg | lime mg | lavender mg |
|---|---|---|---|---|---|
| coat1_gelatin_blank | gelatin | 144.04 | 180.0 | 0.0 | 0.0 |
| coat2_cocoa_butter_blank | cocoa_butter | 124.99 | 113.7 | 0.0 | 0.0 |
| coat3_isomalt_lavender | isomalt | 233.05 | 337.9 | 0.0 | 1.143 |
| coat4_gelatin_blank | gelatin | 305.64 | 382.1 | 0.0 | 0.0 |
| coat5_isomalt_blank | isomalt | 0.51 | 0.7 | 0.0 | 0.0 |
| pockets_gelatin_lavender | gelatin | 87.06 | 108.8 | 0.0 | 0.857 |
| channels_gelatin_lime | gelatin | 9.48 | 11.9 | 2.0 | 0.0 |
