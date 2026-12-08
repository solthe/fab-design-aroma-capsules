# E31 design (non-concentric): sequential

Source: `sim/runs/v2/e31/b/sequential_s2.json` (best of the E31b seeds, loss 0.0136). This design has pockets/channels, so it cannot
be built by casting concentric coats: it is made by multi-material extrusion printing (`sim/e31c_fab.py` writes the
G-code; two hemispheres printed flat side down, then joined). Here only a 4x cut-away display model is provided
(`sequential_e31_cutaway_x4.3mf`, bodies also as STL).

| body | material | volume mm^3 | mass mg | lime mg | lavender mg |
|---|---|---|---|---|---|
| coat1_gelatin_lime | gelatin | 135.32 | 169.1 | 2.0 | 0.0 |
| coat2_isomalt_lavender | isomalt | 147.67 | 214.1 | 0.0 | 0.078 |
| coat3_isomalt_lavender | isomalt | 107.54 | 155.9 | 0.0 | 1.048 |
| coat4_gelatin_blank | gelatin | 510.69 | 638.4 | 0.0 | 0.0 |
| coat5_gelatin_blank | gelatin | 1.02 | 1.3 | 0.0 | 0.0 |
| pockets_gelatin_lavender | gelatin | 1.36 | 1.7 | 0.0 | 0.873 |
| channels_gelatin_blank | gelatin | 1.18 | 1.5 | 0.0 | 0.0 |
