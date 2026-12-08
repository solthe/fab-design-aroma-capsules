# E31 design (non-concentric): alternating

Source: `sim/runs/v2/e31/b/alternating_s2.json` (best of the E31b seeds, loss 0.0146). This design has pockets/channels, so it cannot
be built by casting concentric coats: it is made by multi-material extrusion printing (`sim/e31c_fab.py` writes the
G-code; two hemispheres printed flat side down, then joined). Here only a 4x cut-away display model is provided
(`alternating_e31_cutaway_x4.3mf`, bodies also as STL).

| body | material | volume mm^3 | mass mg | lime mg | lavender mg |
|---|---|---|---|---|---|
| coat1_gelatin_lime | gelatin | 205.21 | 256.5 | 1.084 | 0.0 |
| coat2_isomalt_lavender | isomalt | 188.45 | 273.3 | 0.0 | 0.061 |
| coat3_gelatin_lavender | gelatin | 134.89 | 168.6 | 0.0 | 1.939 |
| coat4_gelatin_blank | gelatin | 113.03 | 141.3 | 0.0 | 0.0 |
| coat5_gelatin_blank | gelatin | 252.15 | 315.2 | 0.0 | 0.0 |
| pockets_gelatin_lime | gelatin | 2.65 | 3.3 | 0.916 | 0.0 |
| channels_gelatin_blank | gelatin | 8.41 | 10.5 | 0.0 | 0.0 |
