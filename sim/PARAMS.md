# Simulator parameters and where they come from

Replaces the checkpoint's placeholder dissolution speeds. [INF] = our estimate from the cited
numbers, not a value read in a paper. All are uncertain; the robust-design experiment samples them.

| Parameter | Value used | Range sampled | Source |
|---|---|---|---|
| Isomalt recession, sucking | 5 µm/s | 2.5–10 | Hard candy ~15 min oral dissolution, isomalt (Palatinit) 15.8 min vs sucrose 14.5 min in vitro (US 4971798, US 6458400); sucrose recession ≈ 2.8 µm/s in 30 cm/s flow (Huang, Moore & Ristroph 2015, JFM 765 R3) [INF] |
| Isomalt chewing factor | ×10 | ×4–×20 | brittle glass shatters on bite; no direct measurement found [INF, least certain] |
| Gelatin recession, sucking | 80 µm/s | 50–150 | digimouth fitted gummy disc value v36 = 50–150 µm/s (Peltier et al. 2026, bioRxiv 10.64898/2026.10.01.755679, example scripts) |
| Gelatin chewing factor | ×1.25 | ×1–×2 | digimouth chew factor 1.25 |
| Cocoa butter recession, sucking | 15 µm/s | 8–30 | heat-transfer-limited melting, h≈200–500 W/m²K, ΔT 3–5 K, latent+sensible ≈ 70 J/g [INF]; chocolate oral processing ~20 s |
| Cocoa butter chewing factor | ×2.5 | ×1.5–×4 | [INF] |
| Fat retention (air fraction), lime / lavender | 0.20 / 0.67 | 0.1–0.33 / 0.5–0.9 | log Kow limonene 4.57, linalool 2.97 (PubChem); fat lowers in-nose release more for lipophilic aroma (Frank et al. 2011, JAFC 10.1021/jf104376b) [INF factor] |
| Mouth-air washout τ | 5 s | 2–10 | oral air 37 cm³, breath 250 cm³/s, chewing 1.5 Hz (digimouth; Trelea et al. 2008) [INF] |
| First bite | 3 s (smooth step, width 0.25 s) | 1.5–6 | checkpoint assumption; chewing frequency 1.46 ± 0.21 Hz (Farella) |
| Aroma diffusion in gelatin (hifi only) | 5e-10 m²/s | — | limonene 6.8e-10, linalool 6.3e-10 m²/s in water (Niinemets & Reichstein 2002), ×0.5–0.9 in gel [INF] |
| Capsule radius | 6 mm | — | proposal (≤ 12 mm across) |
| Grid | optimization dx = 0.15 mm, dt = 0.05 s (checkpoint fast_config); verification dx = 0.1 mm | — | — |
| Printed bead | 0.8 mm × 0.4 mm | 1.2 × 0.6 | extrusion food printing nozzles 0.5–2 mm, layer ≈ 0.8 × nozzle; chocolate 0.78 mm at 32 °C (Mantihal 2017) |
| Panned / dipped shell | ≥ 0.5 mm per shell in design | — | panning adds ~10–50 µm per charge [INF] |
