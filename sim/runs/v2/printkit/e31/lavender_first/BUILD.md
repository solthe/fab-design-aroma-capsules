# E31 design (non-concentric): lavender first

Source: `sim/runs/v2/e31/b/lavender_first_s1.json` (best of the E31b seeds, loss 0.0092). This design has pockets/channels, so it cannot
be built by casting concentric coats: it is made by multi-material extrusion printing (`sim/e31c_fab.py` writes the
G-code; two hemispheres printed flat side down, then joined). Here only a 4x cut-away display model is provided
(`lavender_first_e31_cutaway_x4.3mf`, bodies also as STL).

| body | material | volume mm^3 | mass mg | lime mg | lavender mg |
|---|---|---|---|---|---|
| coat1_gelatin_lavender | gelatin | 190.41 | 238.0 | 0.0 | 0.81 |
| coat2_gelatin_blank | gelatin | 255.72 | 319.7 | 0.032 | 0.0 |
| coat3_gelatin_lime | gelatin | 168.16 | 210.2 | 0.307 | 0.0 |
| coat4_gelatin_lime | gelatin | 86.17 | 107.7 | 0.397 | 0.0 |
| coat5_cocoa_butter_blank | cocoa_butter | 172.7 | 157.2 | 0.0 | 0.0 |
| pockets_gelatin_lime | gelatin | 28.59 | 35.7 | 1.264 | 0.0 |
| channels_gelatin_lavender | gelatin | 3.03 | 3.8 | 0.0 | 1.19 |
