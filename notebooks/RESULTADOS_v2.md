# RESULTADOS v2

Generado por `modelo-actual.ipynb` el 2026-12-23 01:38. Python 3.13.7, NumPy 2.3.3, SciPy 1.16.2, Matplotlib 3.10.6, Windows-11-10.0.26300-SP0.

Caso nominal: T_e = 3 eV (caída de vaina 14.04 V), δ_v = 0.025 mm, B0 = 0.5 T. Media ± desviación estándar muestral sobre las semillas 1..10 (N = 4000 iones por corrida), salvo indicación. ṁ = 1.1623 mg/s.

## Dimensionamiento y punto de operación

r_c = 0.339, r_a = 2.653, L_a = 4.490, L_c = 3.143 cm; eta = 0.9418. ṁ = 1.1623 mg/s, ξ = J/J_ci = 1.00, Isp = 890 s. Onset en ξ = 2 (LaPointe et al. 2004): ṁ_onset = 0.29 mg/s; margen 2.0x en corriente y 4.0x en flujo. Geometría invariante para λ_ion entre 1 y 4 cm. r_c mínimo por J_max y esbeltez: 0.297 cm.

## Caso base

| Destino | % |
|---|---|
| escape | 84.08 ± 0.35 |
| barril | 9.91 ± 0.36 |
| punta | 0.00 ± 0.00 |
| anodo | 5.54 ± 0.34 |
| backplate | 0.00 ± 0.00 |
| E de impacto (eV) | 16.48 ± 0.12 |

## Carga iónica sobre el cátodo (caso base)

| Emisor | Q_kin (W) | Q_rec (W) | Q (W) | recombinación |
|---|---|---|---|---|
| W puro | 4.59 ± 0.16 | 3.13 ± 0.11 | 7.72 ± 0.27 | 41 % |
| W toriado | 4.59 ± 0.16 | 3.65 ± 0.13 | 8.24 ± 0.29 | 44 % |

## Comparación de topologías (carga relativa pareada por semilla)

| Configuración | Escape (%) | Barril (%) | Ánodo (%) | Q (W) | Carga rel. (%) |
|---|---|---|---|---|---|
| Base (cobre, 0.5 T) | 84.08 ± 0.35 | 9.91 ± 0.36 | 5.54 ± 0.34 | 7.72 ± 0.27 | 100 ± 0 |
| HTS uniforme (5 T) | 91.12 ± 0.39 | 2.29 ± 0.28 | 6.11 ± 0.39 | 1.78 ± 0.22 | 23 ± 3 |
| HTS cusp (0.5 + 1 T) | 49.46 ± 1.04 | 11.64 ± 0.61 | 12.73 ± 0.30 | 9.56 ± 0.53 | 124 ± 4 |

## Espesor numérico de vaina

| B0 (T) | δ_v (mm) | Barril (%) | E (eV) | Q (W) |
|---|---|---|---|---|
| 0.5 | 0.0125 | 9.83 ± 0.34 | 16.56 ± 0.12 | 7.68 ± 0.26 |
| 0.5 | 0.025 | 9.91 ± 0.36 | 16.48 ± 0.12 | 7.72 ± 0.27 |
| 0.5 | 0.05 | 10.09 ± 0.35 | 16.33 ± 0.14 | 7.82 ± 0.28 |
| 0.5 | 0.1 | 10.46 ± 0.37 | 16.01 ± 0.17 | 8.03 ± 0.29 |
| 0.5 | 0.25 | 11.59 ± 0.40 | 15.19 ± 0.22 | 8.65 ± 0.30 |
| 0.5 | 0.5 | 13.40 ± 0.44 | 14.14 ± 0.28 | 9.62 ± 0.33 |
| 0.5 | 1 | 16.55 ± 0.51 | 12.72 ± 0.20 | 11.30 ± 0.35 |
| 0.5 | 2 | 21.96 ± 0.65 | 11.20 ± 0.18 | 14.17 ± 0.39 |
| 5 | 0.0125 | 2.19 ± 0.29 | 16.67 ± 0.22 | 1.72 ± 0.23 |
| 5 | 0.025 | 2.29 ± 0.28 | 16.32 ± 0.30 | 1.78 ± 0.22 |
| 5 | 0.05 | 2.51 ± 0.28 | 15.67 ± 0.41 | 1.90 ± 0.22 |
| 5 | 0.1 | 2.94 ± 0.31 | 14.63 ± 0.44 | 2.14 ± 0.24 |
| 5 | 0.25 | 4.37 ± 0.33 | 12.90 ± 0.33 | 2.97 ± 0.23 |
| 5 | 0.5 | 6.33 ± 0.36 | 11.38 ± 0.40 | 4.05 ± 0.25 |
| 5 | 1 | 7.66 ± 0.46 | 9.09 ± 0.27 | 4.41 ± 0.29 |
| 5 | 2 | 7.25 ± 0.48 | 6.49 ± 0.23 | 3.66 ± 0.26 |

Carga relativa HTS/base: δ_v = 0.0125 mm: 22 ± 3 %; δ_v = 0.025 mm: 23 ± 3 %; δ_v = 0.05 mm: 24 ± 2 %; δ_v = 0.1 mm: 27 ± 2 %; δ_v = 0.25 mm: 34 ± 2 %; δ_v = 0.5 mm: 42 ± 2 %; δ_v = 1 mm: 39 ± 2 %; δ_v = 2 mm: 26 ± 2 %

Verificación del paso temporal (δ_v = 0.0125 mm, dt/2 menos dt, semillas 1..3): B0 = 0.5 T: ΔQ = -0.00 ± 0.02 W, ΔE = -0.04 ± 0.10 eV; B0 = 5 T: ΔQ = -0.00 ± 0.02 W, ΔE = -0.09 ± 0.32 eV

Verificación del paso temporal a T_e = 5 eV (dt/2 menos dt): Δcola = -0.34 ± 0.15 %, ΔE = -0.15 ± 0.12 eV, ΔQ = -0.04 ± 0.03 W

## Forma de la pared del ánodo (caso base, diferencia pareada con la pared nominal)

| a_pared (cm) | Escape (%) | Barril (%) | Ánodo (%) | Δ ánodo (pp) |
|---|---|---|---|---|
| 4 | 84.08 ± 0.35 | 9.91 ± 0.36 | 5.54 ± 0.34 | 0.00 ± 0.00 |
| 3.5 | 84.60 ± 0.39 | 9.91 ± 0.36 | 5.01 ± 0.36 | -0.52 ± 0.10 |
| 3 | 84.72 ± 0.39 | 9.91 ± 0.36 | 4.90 ± 0.33 | -0.64 ± 0.12 |
| 2.5 | 84.78 ± 0.41 | 9.91 ± 0.36 | 4.84 ± 0.35 | -0.70 ± 0.14 |

## Cierre termoiónico (T_base = 800 K, q(z) de cada semilla)

| Emisor | V_c (V) | T_punta (K) | Margen (K) | Evap. (g/h) | Evap. (ng/C) | Vida, 10 % de la masa |
|---|---|---|---|---|---|---|
| W puro | 3.265 ± 0.001 | 3584.6 ± 0.0 | 110 | ~0.3 | ~400 | ~7 h |
| W toriado | 1.629 ± 0.001 | 2704.7 ± 0.1 | 990 | ~3e-05 | ~0.03 | ~9 años |

## Schottky (campo uniforme sobre el emisor)

| Emisor | E (V/m) | ΔΦ (eV) | V_c (V) | T_punta (K) | Margen (K) | Vida |
|---|---|---|---|---|---|---|
| W puro | 0e+00 | 0.000 | 3.265 | 3585 | 110 | ~7 h |
| W puro | 1e+06 | 0.038 | 3.200 | 3557 | 138 | ~9 h |
| W puro | 1e+07 | 0.120 | 3.063 | 3497 | 198 | ~20 h |
| W puro | 1e+08 | 0.379 | 2.657 | 3308 | 387 | ~80 h |
| W toriado | 0e+00 | 0.000 | 1.629 | 2705 | 990 | ~9 años |
| W toriado | 1e+06 | 0.038 | 1.580 | 2670 | 1025 | ~20 años |
| W toriado | 1e+07 | 0.120 | 1.479 | 2594 | 1101 | ~50 años |
| W toriado | 1e+08 | 0.379 | 1.190 | 2353 | 1342 | ~3000 años |

## Toriado: cobertura de Th y par inferido en el arco (q(z) promedio)

| Caso | Φ (eV) | A (A/cm²K²) | V_c (V) | T_punta (K) | Margen (K) | Evap. (ng/C) | Vida |
|---|---|---|---|---|---|---|---|
| θ = 1 (referencia) | 2.630 | 3.00 | 1.629 | 2705 | 990 | ~0.03 | ~9 años |
| θ = 0.95 | 2.711 | 1.50 | 1.974 | 2933 | 762 | ~0.6 | ~4000 h |
| θ = 0.83 | 2.943 | 2.08 | 2.217 | 3076 | 619 | ~3 | ~800 h |
| θ = 0.72 | 3.151 | 3.74 | 2.312 | 3129 | 566 | ~6 | ~500 h |
| θ = 0.56 | 3.453 | 7.76 | 2.489 | 3223 | 472 | ~10 | ~200 h |
| θ = 0.43 | 3.692 | 10.86 | 2.733 | 3345 | 350 | ~50 | ~60 h |
| θ = 0.25 | 4.054 | 15.81 | 3.184 | 3550 | 145 | ~300 | ~10 h |
| arco, Φ = 2.49 eV | 2.490 | 1.00 | 1.782 | 2811 | 884 | ~0.1 | ~2 años |
| arco, Φ = 2.73 eV | 2.730 | 1.00 | 2.171 | 3050 | 645 | ~2 | ~1000 h |

Medido (Auweter-Kurtz et al. 1993; W con 2 % de ThO2 en argón purificado, 0,8–3 kA): T_punta 2949–3319 K; erosión estacionaria 1.3–5.4 ng/C.

## Robustez del cierre

**W puro.** ±10 % en k y ε: |ΔT_punta| ≤ 3.2 K, V_c entre -5.1 y +5.0 %. T_base 600–1000 K: T_punta 3582–3588 K. Nodos 51–801: T_punta entre 3582.53 y 3584.72 K. T_amb 300–1500 K: ΔT_punta hasta -3.0 K, ΔV_c hasta -0.106 V. Carga iónica: ΔT_max = 8.1 K a V_c fijo; ΔT_punta = -0.47 K cerrando de nuevo (V_c 3.279 -> 3.265 V).

**W toriado.** ±10 % en k y ε: |ΔT_punta| ≤ 2.5 K, V_c entre -6.5 y +6.5 %. T_base 600–1000 K: T_punta 2695–2714 K. Nodos 51–801: T_punta entre 2703.85 y 2704.71 K. T_amb 300–1500 K: ΔT_punta hasta -6.9 K, ΔV_c hasta -0.111 V. Carga iónica: ΔT_max = 12.9 K a V_c fijo; ΔT_punta = -1.29 K cerrando de nuevo (V_c 1.647 -> 1.629 V).

Enfriamiento por emisión aplicado donde ocurre (calentamiento bruto en la cara), W puro: T_punta 3606 K (+22 K; margen 89 K), evaporación ×1.1.
Enfriamiento por emisión aplicado donde ocurre (calentamiento bruto en la cara), W toriado: T_punta 2742 K (+38 K; margen 953 K), evaporación ×1.5.

## Diagnósticos del punto de operación

| Emisor | Bi (L = r_c) | Cond. base / I·V_c | J_punta (A/cm²) | Cara | Último mm | ⟨2k_BT/e⟩ (V) | Bruto (W) |
|---|---|---|---|---|---|---|---|
| W puro | 0.135 | 37.6 % | 364 | 59.2 % | 81.7 % | 0.604 | 1858 (18.6 %) |
| W toriado | 0.049 | 58.8 % | 276 | 44.8 % | 64.9 % | 0.449 | 1045 (10.5 %) |

## Cotas de erosión mecánica (Yamamura y Tawara 1996; T_e = 5 eV)

Umbral Ar -> W: 34.0 eV. Impactos sobre el umbral: 0.18 ± 0.20 %. Sputtering por Ar+ con Y(E) de cada impacto (energía exacta, 40 semillas): 0.081 ± 0.186 µg/h por semilla; tasa agregada 0.081 µg/h, IC bootstrap al 95 %: 0.036–0.147 µg/h (cota: 0.147 µg/h). 29 impactos arrancan átomos; el mayor aporta el 34 % y los tres mayores el 50 %.

Sin Schottky, W puro: evaporación 2.93e+05 µg/h; razón evaporación/sputtering 10^6.6 (frente a la cota, 10^6.3)
Sin Schottky, W toriado: evaporación 26.3 µg/h; razón evaporación/sputtering 10^2.5 (frente a la cota, 10^2.3)
Ar2+ (impacto ≈ 49.2 eV, Y = 2.6e-03): fracción que igualaría la evaporación de W puro: 5.7e+03 %
Ar2+ (impacto ≈ 49.2 eV, Y = 2.6e-03): fracción que igualaría la evaporación de W toriado: 0.51 %
Con Schottky (E = 1e+06 V/m), W puro: T_punta = 3557 K; razón evaporación/sputtering 10^6.5 (frente a la cota, 10^6.2); Ar2+ que la igualaría: 4.6e+03 %
Con Schottky (E = 1e+07 V/m), W puro: T_punta = 3497 K; razón evaporación/sputtering 10^6.2 (frente a la cota, 10^6.0); Ar2+ que la igualaría: 2.8e+03 %
Con Schottky (E = 1e+06 V/m), W toriado: T_punta = 2670 K; razón evaporación/sputtering 10^2.3 (frente a la cota, 10^2.0); Ar2+ que la igualaría: 0.31 %
Con Schottky (E = 1e+07 V/m), W toriado: T_punta = 2594 K; razón evaporación/sputtering 10^1.8 (frente a la cota, 10^1.5); Ar2+ que la igualaría: 0.1 %

## Sensibilidades y cifras de apoyo (sección 25)

### Sensibilidad a la inyección

| Perfil radial | T_i (eV) | Barril 0.5 T (%) | Q 0.5 T (W) | Barril 5 T (%) | Q 5 T (W) | HTS/base (%) |
|---|---|---|---|---|---|---|
| inv_r | 0.5 | 8.07 ± 0.43 | 5.90 ± 0.31 | 1.51 ± 0.22 | 1.08 ± 0.15 | 18 ± 2 |
| inv_r | 1.5 | 9.91 ± 0.36 | 7.72 ± 0.27 | 2.29 ± 0.28 | 1.78 ± 0.22 | 23 ± 3 |
| inv_r | 3 | 10.49 ± 0.40 | 8.89 ± 0.31 | 3.05 ± 0.31 | 2.63 ± 0.28 | 30 ± 3 |
| uniforme | 0.5 | 3.19 ± 0.29 | 2.34 ± 0.22 | 0.44 ± 0.07 | 0.31 ± 0.05 | 13 ± 2 |
| uniforme | 1.5 | 4.49 ± 0.38 | 3.54 ± 0.31 | 0.76 ± 0.14 | 0.59 ± 0.11 | 17 ± 3 |
| uniforme | 3 | 5.09 ± 0.36 | 4.38 ± 0.31 | 1.07 ± 0.23 | 0.93 ± 0.20 | 21 ± 4 |
| volumen | 0.5 | 1.01 ± 0.16 | 0.75 ± 0.12 | 0.09 ± 0.03 | 0.06 ± 0.02 | 8 ± 3 |
| volumen | 1.5 | 1.56 ± 0.28 | 1.24 ± 0.22 | 0.14 ± 0.05 | 0.11 ± 0.03 | 9 ± 4 |
| volumen | 3 | 2.03 ± 0.24 | 1.79 ± 0.21 | 0.22 ± 0.06 | 0.19 ± 0.05 | 11 ± 3 |

Pared cilíndrica (r = r_a): escape 66.34 ± 0.66 %, barril 9.91 ± 0.36 %, ánodo 23.28 ± 0.56 % (Δ ánodo frente a la divergente nominal: 17.75 ± 0.58 pp)
Cusp referencia, campo exacto (0.5 + 1 T): escape 49.46 ± 1.04, barril 11.64 ± 0.61, punta 0.67 ± 0.09, ánodo 12.73 ± 0.30, placa base 15.21 ± 0.55, atrapados 10.29 ± 0.38 %; Q 9.56 ± 0.53 W; carga relativa 124 ± 4 %
Cusp invertido, campo exacto (0.5 + 1 T): escape 30.18 ± 0.55, barril 23.98 ± 0.76, punta 0.86 ± 0.09, ánodo 6.45 ± 0.57, placa base 16.76 ± 0.42, atrapados 21.78 ± 0.61 %; Q 19.24 ± 0.61 W; carga relativa 249 ± 9 %
Cusp referencia, perfil paraxial (0.5 + 1 T): escape 24.43 ± 0.92, barril 13.80 ± 0.48, punta 0.99 ± 0.15, ánodo 26.10 ± 0.47, placa base 30.74 ± 0.78, atrapados 3.95 ± 0.28 %; Q 11.48 ± 0.42 W; carga relativa 149 ± 4 %
Cusp invertido, perfil paraxial (0.5 + 1 T): escape 29.55 ± 0.73, barril 21.99 ± 0.78, punta 0.92 ± 0.17, ánodo 30.70 ± 0.66, placa base 8.29 ± 0.50, atrapados 8.55 ± 0.43 %; Q 17.69 ± 0.64 W; carga relativa 229 ± 8 %

T_e = 5 eV con 40 semillas: 29 de 16164 impactos sobre 34.0 eV (0.18 %, intervalo de Poisson al 95 %: 0.12–0.26 %); por semilla 0.18 ± 0.20 %, impacto máximo 39.6 eV; sputtering 0.081 ± 0.186 µg/h, cota (IC bootstrap al 95 %) 0.147 µg/h. Energía exacta; con la registrada en el paso de cruce serían 61 impactos sobre el umbral
  frente a la evaporación de W puro sin Schottky (2.93e+05 µg/h): 10^6.3 sobre la cota
  frente a la evaporación de W toriado sin Schottky (26.3 µg/h): 10^2.3 sobre la cota
  W puro con Schottky (E = 1e+06 V/m, 2.35e+05 µg/h): 10^6.2 sobre la cota
  W puro con Schottky (E = 1e+07 V/m, 1.44e+05 µg/h): 10^6.0 sobre la cota
  W toriado con Schottky (E = 1e+06 V/m, 16 µg/h): 10^2.0 sobre la cota
  W toriado con Schottky (E = 1e+07 V/m, 5.18 µg/h): 10^1.5 sobre la cota

Umbral en la caída de vaina (impacto medio = umbral; aporte de inyección 2.34 eV): Ar+ Δφ ≥ 31.6 V (T_e ≥ 6.8 eV); Ar2+ Δφ ≥ 15.8 V (T_e ≥ 3.4 eV)

Flujo iónico al cátodo del modelo: 1.74e+18 iones/s; flujo de Bohm sobre el barril (T_e = 3 eV): 1.1e+18 con n_e = 1e+18, 1.1e+19 con n_e = 1e+19, 1.1e+20 con n_e = 1e+20 m^-3; el del modelo equivale a n_e ≈ 1.6e+18 m^-3
W puro: aporte electrónico 2.92 W sobre 7.72 W iónicos (x1.38); cerrando de nuevo, ΔT_punta = -0.18 K, V_c 3.2653 -> 3.2600 V
W toriado: aporte electrónico 2.40 W sobre 8.24 W iónicos (x1.29); cerrando de nuevo, ΔT_punta = -0.38 K, V_c 1.6288 -> 1.6235 V

| Emisor | Variante | V_c (V) | T_punta (K) | ΔT_punta (K) |
|---|---|---|---|---|
| W puro | Φ -0.05 eV | 3.180 | 3548 | -36 |
| W puro | Φ +0.05 eV | 3.351 | 3621 | +36 |
| W puro | cara emisora x0.5 | 3.453 | 3663 | +79 |
| W puro | cara emisora x0.33 | 3.539 | 3698 | +114 |
| W toriado | Φ -0.05 eV | 1.565 | 2659 | -46 |
| W toriado | Φ +0.05 eV | 1.694 | 2751 | +46 |
| W toriado | cara emisora x0.5 | 1.705 | 2758 | +53 |
| W toriado | cara emisora x0.33 | 1.737 | 2780 | +75 |

W puro: el sputtering local supera a la evaporación en 6 de 10 intervalos del barril (60 % de su longitud); totales sobre el barril: sputtering 0.081 µg/h, evaporación 8.32e+04 µg/h (sin la cara)

W toriado: el sputtering local supera a la evaporación en 8 de 10 intervalos del barril (80 % de su longitud); totales sobre el barril: sputtering 0.081 µg/h, evaporación 7.98 µg/h (sin la cara)

Evaporación en vacío a 2273 K: Lassner 6.2e-11 g/(cm² s), HKL 1e-11 g/(cm² s), razón 6.18 (p(T) extrapolada bajo 2600 K)
Evaporación en vacío a 2773 K: Lassner 7e-08 g/(cm² s), HKL 3.6e-08 g/(cm² s), razón 1.93
Evaporación en vacío a 3273 K: Lassner 2.5e-05 g/(cm² s), HKL 1.1e-05 g/(cm² s), razón 2.37

W puro: retroceso de la cara de la punta por evaporación ~ 0.3 mm/h (1 mm en ~ 3 h)
W toriado: retroceso de la cara de la punta por evaporación ~ 3e-05 mm/h (1 mm en ~ 4 años)

Φ efectiva de la serie θ que reproduce lo medido por Auweter-Kurtz et al.: erosión 1.3–5.4 ng/C -> 2.81–3.13 eV; T_punta 2949–3319 K -> 2.74–3.64 eV; T_punta del DTF 3000–3150 K -> 2.82–3.22 eV

ṁ con C_T = ln(r_a/r_c + 1): 1.230 mg/s (+5.8 % frente a 1.162 mg/s con C_T = ln(r_a/r_c))
ṁ con C_T = ln(r_a/r_c) + 3/4 (fórmula de Maecker completa): 1.586 mg/s (+36.4 %)
W puro: I·V_c / carga iónica = 94; con la misma corriente y el mismo V_c, a 5 mg/s (Zheng et al. 2026) sería 22
W toriado: I·V_c / carga iónica = 44; con la misma corriente y el mismo V_c, a 5 mg/s (Zheng et al. 2026) sería 10

Nacidos dentro de la vaina numérica (caso base): 0.22 % de la población y 2.2 % de los impactos; incluirlos cambia la energía media en -1.00 ± 0.45 % y la carga en 1.65 ± 0.83 %

T_e = 3 eV, inv_r, T_i = 0.5 eV: 0 de 3229 impactos sobre 34.0 eV (0.00 %), máximo 19.2 eV
T_e = 3 eV, inv_r, T_i = 1.5 eV: 0 de 3963 impactos sobre 34.0 eV (0.00 %), máximo 27.2 eV
T_e = 3 eV, inv_r, T_i = 3 eV: 6 de 4198 impactos sobre 34.0 eV (0.14 %), máximo 40.3 eV
T_e = 3 eV, uniforme, T_i = 0.5 eV: 0 de 1274 impactos sobre 34.0 eV (0.00 %), máximo 18.1 eV
T_e = 3 eV, uniforme, T_i = 1.5 eV: 0 de 1796 impactos sobre 34.0 eV (0.00 %), máximo 27.6 eV
T_e = 3 eV, uniforme, T_i = 3 eV: 8 de 2036 impactos sobre 34.0 eV (0.39 %), máximo 41.2 eV
T_e = 3 eV, volumen, T_i = 0.5 eV: 0 de 405 impactos sobre 34.0 eV (0.00 %), máximo 18.1 eV
T_e = 3 eV, volumen, T_i = 1.5 eV: 0 de 622 impactos sobre 34.0 eV (0.00 %), máximo 26.3 eV
T_e = 3 eV, volumen, T_i = 3 eV: 8 de 812 impactos sobre 34.0 eV (0.99 %), máximo 41.2 eV

Prevaina magnética rho_s = c_s/omega_ci (T_e nominal): 2.23 mm a 0.5 T; 0.22 mm a 5 T

base (20 semillas, T_e = 3 eV): E media registrada 16.52 ± 0.11 eV, exacta 16.49 ± 0.10 eV; Q exacta/registrada -0.12 ± 0.11 %; error del registro +0.032 eV de media y 0.71 eV de desviación; impactos sobre el umbral: 0 registrados, 0 exactos, de 8020
Te5 (40 semillas, T_e = 5 eV): E media registrada 25.90 ± 0.15 eV, exacta 25.78 ± 0.13 eV; Q exacta/registrada -0.31 ± 0.19 %; error del registro +0.113 eV de media y 1.50 eV de desviación; impactos sobre el umbral: 61 registrados, 29 exactos, de 16164
Te5_dt2 (3 semillas, T_e = 5 eV): E media registrada 25.68 ± 0.18 eV, exacta 25.69 ± 0.18 eV; Q exacta/registrada 0.04 ± 0.01 %; error del registro -0.013 eV de media y 0.75 eV de desviación; impactos sobre el umbral: 1 registrados, 1 exactos, de 1163

v_z libre, 0.5 T: escape 61.36 ± 0.57, barril 15.27 ± 0.70, punta 0.62 ± 0.07, ánodo 4.20 ± 0.32, placa base 17.83 ± 0.37 %; Q 12.33 ± 0.55 W
v_z libre, 5 T: escape 69.17 ± 0.43, barril 4.82 ± 0.38, punta 0.49 ± 0.16, ánodo 4.35 ± 0.37, placa base 20.44 ± 0.43 %; Q 4.11 ± 0.32 W
v_z libre: carga HTS/base 33 ± 2 % (reducción 67 %); a 0.5 T, 0 de 6355 impactos sobre 34.0 eV (energía exacta)

W puro, s = 0.1: V_c = 3.211 V, T_punta = 3562 K (-23 K)
W puro, s = 0.2: V_c = 3.153 V, T_punta = 3536 K (-48 K)
W puro, s = 0.3: V_c = 3.088 V, T_punta = 3508 K (-76 K)
W toriado, s = 0.1: V_c = 1.599 V, T_punta = 2683 K (-22 K)
W toriado, s = 0.2: V_c = 1.566 V, T_punta = 2659 K (-45 K)
W toriado, s = 0.3: V_c = 1.531 V, T_punta = 2633 K (-72 K)
W puro, r_c = 0.297 cm (mismo q(z) y L_c): V_c = 2.715 V, T_punta = 3635 K (+50 K; 60 K bajo la fusión)
W toriado, r_c = 0.297 cm (mismo q(z) y L_c): V_c = 1.342 V, T_punta = 2748 K (+43 K; 947 K bajo la fusión)
W puro, r_c = 0.400 cm (mismo q(z) y L_c): V_c = 4.139 V, T_punta = 3523 K (-62 K; 172 K bajo la fusión)
W toriado, r_c = 0.400 cm (mismo q(z) y L_c): V_c = 2.093 V, T_punta = 2652 K (-53 K; 1043 K bajo la fusión)
W puro, r_c = 0.500 cm (mismo q(z) y L_c): V_c = 5.741 V, T_punta = 3443 K (-142 K; 252 K bajo la fusión)
W toriado, r_c = 0.500 cm (mismo q(z) y L_c): V_c = 2.962 V, T_punta = 2584 K (-121 K; 1111 K bajo la fusión)

T_e = 5 eV, T_i = 0.5 eV (40 semillas, energía exacta): 0 de 12968 impactos sobre 34.0 eV (0.00 %, Poisson 95 %: 0.00–0.03 %), máximo 28.8 eV; E media 24.02 eV; sputtering 0.000 µg/h, IC bootstrap 0.000–0.000 µg/h
  sin impactos sobre el umbral: no hay cota de sputtering que comparar
T_e = 5 eV, T_i = 1.5 eV (40 semillas, energía exacta): 29 de 16164 impactos sobre 34.0 eV (0.18 %, Poisson 95 %: 0.12–0.26 %), máximo 39.6 eV; E media 25.78 eV; sputtering 0.081 µg/h, IC bootstrap 0.036–0.147 µg/h
  evaporación / cota: W puro sin Schottky: 2e+06 (10^6.3); W toriado sin Schottky: 180 (10^2.3); W puro con Schottky 1e+06 V/m: 1.6e+06 (10^6.2); W puro con Schottky 1e+07 V/m: 9.81e+05 (10^6.0); W toriado con Schottky 1e+06 V/m: 109 (10^2.0); W toriado con Schottky 1e+07 V/m: 35.3 (10^1.5)
  en ng/C: sputtering 0.0001 (cota 0.00018); la erosión medida por Auweter-Kurtz (1.3–5.4 ng/C) es 7.09e+03–2.95e+04 veces la cota; la evaporación del toriado con el par del arco (0.14–2.4 ng/C), 754–1.33e+04 veces; con monocapa completa (0.033 ng/C), 180 veces
  sputtering medio / evaporación del toriado con monocapa completa: W toriado sin Schottky: 0.0031; W toriado con Schottky 1e+06 V/m: 0.0051; W toriado con Schottky 1e+07 V/m: 0.016; sputtering medio / erosión medida por Auweter-Kurtz: 0.0019–0.0078 %
T_e = 5 eV, T_i = 3 eV (40 semillas, energía exacta): 1033 de 17155 impactos sobre 34.0 eV (6.02 %, Poisson 95 %: 5.66–6.40 %), máximo 55.8 eV; E media 28.19 eV; sputtering 18.865 µg/h, IC bootstrap 15.510–22.464 µg/h
  evaporación / cota: W puro sin Schottky: 1.3e+04 (10^4.1); W toriado sin Schottky: 1.17 (10^0.1); W puro con Schottky 1e+06 V/m: 1.05e+04 (10^4.0); W puro con Schottky 1e+07 V/m: 6.4e+03 (10^3.8); W toriado con Schottky 1e+06 V/m: 0.711 (10^-0.1); W toriado con Schottky 1e+07 V/m: 0.23 (10^-0.6)
  en ng/C: sputtering 0.024 (cota 0.028); la erosión medida por Auweter-Kurtz (1.3–5.4 ng/C) es 46.2–192 veces la cota; la evaporación del toriado con el par del arco (0.14–2.4 ng/C), 4.92–87.1 veces; con monocapa completa (0.033 ng/C), 1.17 veces
  sputtering medio / evaporación del toriado con monocapa completa: W toriado sin Schottky: 0.72; W toriado con Schottky 1e+06 V/m: 1.2; W toriado con Schottky 1e+07 V/m: 3.6; sputtering medio / erosión medida por Auweter-Kurtz: 0.44–1.8 %
Régimen de colisiones. Reintegración de los iones que impactan (caso base, semilla 1): destino reproducido en 100.0 % y z de impacto del barril con diferencia máxima de 0.0e+00 m
  camino recorrido hasta el barril (396 iones): mediana 0.36 cm, media 0.55 cm, percentil 90 1.37 cm, máximo 2.9 cm (L_a = 4.49 cm)
  camino recorrido hasta el ánodo (227 iones): mediana 2.72 cm, media 2.77 cm, percentil 90 4.62 cm, máximo 7.0 cm (L_a = 4.49 cm)
  energía de nacimiento de los iones del barril (mediana) 2.20 eV: Q_CT = 55.9e-20 m², Q_m = 106.9e-20 m² (Phelps 1991, Tabla 7)
  neutros (todo el flujo sin ionizar, T_n = 300 K): u = 323 m/s, n_n ≤ 2.5e+19 m^-3; λ_cx = 7.2 cm (Q_CT) y 3.7 cm (Q_m); iones del barril con al menos un choque antes del impacto: 7.1 % (intercambio de carga) y 12.7 % (transferencia de momento)
  neutros (todo el flujo sin ionizar, T_n = 17405 K): u = 2458 m/s, n_n ≤ 3.3e+18 m^-3; λ_cx = 54.6 cm (Q_CT) y 28.5 cm (Q_m); iones del barril con al menos un choque antes del impacto: 1.0 % (intercambio de carga) y 1.9 % (transferencia de momento)
  Coulomb ion-ion (n_i = 1.6e+18 m^-3, T_i = 1.5 eV): ln Λ = 9.2, λ_ii = 3.16 cm; fracción de los iones del barril con al menos un choque antes del impacto: 15 % (NRL Plasma Formulary (2023), p. 28 (ν_i) y p. 34 (ln Λ ion-ion, caso c))
  Coulomb ion-ion (n_i = 1.0e+19 m^-3, T_i = 1.5 eV): ln Λ = 8.3, λ_ii = 0.56 cm; fracción de los iones del barril con al menos un choque antes del impacto: 47 % (NRL Plasma Formulary (2023), p. 28 (ν_i) y p. 34 (ln Λ ion-ion, caso c))

(u) Cola de sputtering a T_e = 5 eV (40 semillas, energía exacta) según E_th y la prevaina
  E_th = 30.0 eV, prevaina 0.0 eV: 466 de 16164 impactos sobre el umbral (2.88 %); tasa 1.95 µg/h (IC 95 % 1.47–2.46); evaporación del toriado / sputtering (sin Schottky, 1e6 y 1e7 V/m): 14 / 8.2 / 2.7 frente a la media; 11 / 6.5 / 2.1 frente al extremo del IC
  E_th = 30.0 eV, prevaina 2.5 eV: 2439 de 16164 impactos sobre el umbral (15.09 %); tasa 10.5 µg/h (IC 95 % 9.22–11.9); evaporación del toriado / sputtering (sin Schottky, 1e6 y 1e7 V/m): 2.5 / 1.5 / 0.49 frente a la media; 2.2 / 1.3 / 0.43 frente al extremo del IC
  E_th = 32.0 eV, prevaina 0.0 eV: 119 de 16164 impactos sobre el umbral (0.74 %); tasa 0.422 µg/h (IC 95 % 0.265–0.607); evaporación del toriado / sputtering (sin Schottky, 1e6 y 1e7 V/m): 62 / 38 / 12 frente a la media; 43 / 26 / 8.5 frente al extremo del IC
  E_th = 32.0 eV, prevaina 2.5 eV: 653 de 16164 impactos sobre el umbral (4.04 %); tasa 2.39 µg/h (IC 95 % 1.87–2.94); evaporación del toriado / sputtering (sin Schottky, 1e6 y 1e7 V/m): 11 / 6.7 / 2.2 frente a la media; 9 / 5.4 / 1.8 frente al extremo del IC
  E_th = 34.0 eV, prevaina 0.0 eV: 29 de 16164 impactos sobre el umbral (0.18 %); tasa 0.0813 µg/h (IC 95 % 0.0362–0.147); evaporación del toriado / sputtering (sin Schottky, 1e6 y 1e7 V/m): 3.2e+02 / 2e+02 / 64 frente a la media; 1.8e+02 / 1.1e+02 / 35 frente al extremo del IC
  E_th = 34.0 eV, prevaina 2.5 eV: 173 de 16164 impactos sobre el umbral (1.07 %); tasa 0.543 µg/h (IC 95 % 0.362–0.752); evaporación del toriado / sputtering (sin Schottky, 1e6 y 1e7 V/m): 48 / 29 / 9.5 frente a la media; 35 / 21 / 6.9 frente al extremo del IC

(v) Carga iónica escalada (misma corriente, 222 A; ṁ del modelo 1.162 mg/s)
W puro: carga 7.72 W, es decir 6.64 W por mg/s; sin carga, T_punta = 3585.1 K con V_c = 3.2794 V
  ×1.00 (nominal): cerrando de nuevo, V_c = 3.265 V, T_punta -0.5 K, I·V_c / Q = 93.9; con V_c fijo en 3.265 V, T_punta +5.5 K
  ×6.33 (n_e = 1e+19 m^-3): cerrando de nuevo, V_c = 3.191 V, T_punta -3.0 K, I·V_c / Q = 14.5; con V_c fijo en 3.265 V, T_punta +34.2 K
  ×4.30 (ṁ de Zheng et al. 2026, 5 mg/s): cerrando de nuevo, V_c = 3.219 V, T_punta -2.1 K, I·V_c / Q = 21.5; con V_c fijo en 3.265 V, T_punta +23.3 K
  ×18.07 (ṁ de Wu et al. 2020, 21 mg/s): cerrando de nuevo, V_c = 3.027 V, T_punta -9.0 K, I·V_c / Q = 4.8; con V_c fijo en 3.265 V, T_punta +94.4 K
  ×34.42 (ṁ de Zheng et al. 2021, 40 mg/s): cerrando de nuevo, V_c = 2.803 V, T_punta -18.3 K, I·V_c / Q = 2.3; con V_c fijo en 3.265 V, T_punta +170.9 K
W toriado: carga 8.24 W, es decir 7.09 W por mg/s; sin carga, T_punta = 2705.9 K con V_c = 1.6473 V
  ×1.00 (nominal): cerrando de nuevo, V_c = 1.629 V, T_punta -1.3 K, I·V_c / Q = 43.9; con V_c fijo en 1.629 V, T_punta +11.9 K
  ×6.33 (n_e = 1e+19 m^-3): cerrando de nuevo, V_c = 1.531 V, T_punta -8.5 K, I·V_c / Q = 6.5; con V_c fijo en 1.629 V, T_punta +72.8 K
  ×4.30 (ṁ de Zheng et al. 2026, 5 mg/s): cerrando de nuevo, V_c = 1.568 V, T_punta -5.7 K, I·V_c / Q = 9.8; con V_c fijo en 1.629 V, T_punta +50.2 K
  ×18.07 (ṁ de Wu et al. 2020, 21 mg/s): cerrando de nuevo, V_c = 1.314 V, T_punta -26.3 K, I·V_c / Q = 2.0; con V_c fijo en 1.629 V, T_punta +192.9 K
  ×34.42 (ṁ de Zheng et al. 2021, 40 mg/s): cerrando de nuevo, V_c = 1.009 V, T_punta -56.8 K, I·V_c / Q = 0.8; con V_c fijo en 1.629 V, T_punta +334.8 K

(w) Densidad de corriente iónica media del barril 0.0416 A/cm² (caso base)
W puro: la emisión supera a la corriente iónica desde z = 2.11 cm (T = 2304 K), en los últimos 10.4 mm (33 % de L_c); allí cae el 37 % de los impactos del barril
W toriado: la emisión supera a la corriente iónica desde z = 1.57 cm (T = 1606 K), en los últimos 15.7 mm (50 % de L_c); allí cae el 54 % de los impactos del barril

(x) Vaina física, densidad equivalente y línea de campo exacta
  n_e = 1.00e+19 m^-3 (supuesta), T_e = 3 eV: λ_D = 4.1 µm, vaina de Child-Langmuir 10.3 µm
  n_e = 1.58e+18 m^-3 (equivalente al flujo del modelo), T_e = 3 eV: λ_D = 10.2 µm, vaina de Child-Langmuir 25.8 µm
  densidad equivalente: Γ = 0.61 n_e c_s A_barril da 1.58e+18 m^-3; sin el factor 0.61 de la prevaina, 9.64e+17 m^-3
  línea de campo exacta que parte del borde del ánodo (r_a, 0): en z = 1.00 cm queda 1.25 mm por fuera de la pared; en z = 2.00 cm queda 7.18 mm por fuera de la pared; llega como máximo a z = 2.44 cm (L_a = 4.49 cm) y vuelve rodeando la espira, con r máximo 8.2 cm

(y) q(z) sobre el barril en 10 anillos de 3.14 mm, en W/cm² (centro del anillo en cm)
  W puro: 0.16: 0.4696, 0.47: 0.9322, 0.79: 1.2021, 1.10: 1.4172, 1.41: 1.2469, 1.73: 1.2091, 2.04: 1.1110, 2.36: 1.2586, 2.67: 1.3440, 2.99: 1.3467
  W toriado: 0.16: 0.5018, 0.47: 0.9952, 0.79: 1.2825, 1.10: 1.5126, 1.41: 1.3311, 1.73: 1.2906, 2.04: 1.1856, 2.36: 1.3435, 2.67: 1.4346, 2.99: 1.4376

(z) Calentamiento óhmico de la barra (resistividad de Desai et al. 1984, Cuadro 5; misma para el toriado)
W puro: Joule 23.3 W (3.0 veces la carga iónica, 3.2 % de I·V_c); corriente por la cara 130 A; cerrando de nuevo, V_c 3.265 -> 3.216 V y T_punta -1.68 K (3 iteraciones); con V_c fijo, T_punta +18.7 K (3 iteraciones)
W toriado: Joule 17.8 W (2.2 veces la carga iónica, 4.9 % de I·V_c); corriente por la cara 98 A; cerrando de nuevo, V_c 1.629 -> 1.587 V y T_punta -3.13 K (3 iteraciones); con V_c fijo, T_punta +26.1 K (4 iteraciones)

(aa) Blindaje de 0.5 a 5 T con la carga escalada: cambio de T_punta y razón de evaporación
W puro: nominal (×1.00): +0.4 K, evaporación ×1.00; n_e = 1e+19 m^-3 (×6.33): +2.4 K, evaporación ×1.01; ṁ de Zheng et al. 2026, 5 mg/s (×4.30): +1.6 K, evaporación ×1.01; ṁ de Wu et al. 2020, 21 mg/s (×18.07): +7.1 K, evaporación ×1.04; ṁ de Zheng et al. 2021, 40 mg/s (×34.42): +14.5 K, evaporación ×1.07
W toriado: nominal (×1.00): +1.0 K, evaporación ×1.01; n_e = 1e+19 m^-3 (×6.33): +6.6 K, evaporación ×1.08; ṁ de Zheng et al. 2026, 5 mg/s (×4.30): +4.4 K, evaporación ×1.05; ṁ de Wu et al. 2020, 21 mg/s (×18.07): +20.9 K, evaporación ×1.27; ṁ de Zheng et al. 2021, 40 mg/s (×34.42): +46.4 K, evaporación ×1.69

(bb) Potencial ΔV entre la superficie de nacimiento y la del barril (cota de energía, +eΔV por impacto); tasa de sputtering y ΔV que igualaría la evaporación del toriado (sin Schottky, 1e6 y 1e7 V/m)
T_e = 3 eV (10 semillas): ΔV = 0 V: 0 µg/h; ΔV = 5 V: 0 µg/h; ΔV = 10 V: 0.0402 µg/h; ΔV = 15 V: 2.9 µg/h; ΔV = 20 V: 112 µg/h; ΔV que iguala la evaporación del toriado: 17.9 / 17.2 / 15.7 V
T_e = 5 eV (40 semillas): ΔV = 0 V: 0.0813 µg/h; ΔV = 5 V: 3.02 µg/h; ΔV = 10 V: 82.3 µg/h; ΔV = 15 V: 872 µg/h; ΔV = 20 V: 3.02e+03 µg/h; ΔV que iguala la evaporación del toriado: 8.2 / 7.5 / 5.8 V

### (cc) Cifras de apoyo

| B0 (T) | Escape (%) | Barril (%) | Punta (%) | Ánodo (%) | Q (W) | Carga relativa a 0.5 T (%) | Reducción (%) |
|---|---|---|---|---|---|---|---|
| 0 | 73.23 ± 0.73 | 8.56 ± 0.32 | 0.00 ± 0.01 | 17.72 ± 0.68 | 6.61 ± 0.24 | 85.7 ± 1.4 | 14 |
| 0.1 | 77.19 ± 0.68 | 8.97 ± 0.46 | 0.01 ± 0.01 | 13.36 ± 0.51 | 6.92 ± 0.34 | 89.7 ± 3.7 | 10 |
| 0.25 | 81.34 ± 0.44 | 10.37 ± 0.43 | 0.01 ± 0.01 | 7.82 ± 0.40 | 8.03 ± 0.33 | 104.1 ± 4.1 | -4 |
| 0.5 | 84.08 ± 0.35 | 9.91 ± 0.36 | 0.00 ± 0.00 | 5.54 ± 0.34 | 7.72 ± 0.27 | 100.0 ± 0.0 | 0 |
| 1 | 87.01 ± 0.45 | 7.45 ± 0.45 | 0.01 ± 0.01 | 5.06 ± 0.30 | 5.84 ± 0.35 | 75.6 ± 3.0 | 24 |
| 2 | 89.35 ± 0.54 | 4.72 ± 0.45 | 0.00 ± 0.01 | 5.46 ± 0.39 | 3.69 ± 0.36 | 47.8 ± 4.1 | 52 |
| 5 | 91.12 ± 0.39 | 2.29 ± 0.28 | 0.00 ± 0.01 | 6.11 ± 0.39 | 1.78 ± 0.22 | 23.0 ± 2.5 | 77 |

| N | Barril (%) | Escape (%) | E (eV) |
|---|---|---|---|
| 2000 | 10.03 ± 0.74 | 83.91 ± 0.76 | 16.50 ± 0.13 |
| 4000 | 9.91 ± 0.36 | 84.08 ± 0.35 | 16.48 ± 0.12 |
| 8000 | 9.92 ± 0.45 | 83.83 ± 0.54 | 16.49 ± 0.08 |

| T_e (eV) | Δφ (V) | Barril (%) | E (eV) | E - Δφ (eV) |
|---|---|---|---|---|
| 1 | 4.68 | 9.90 ± 0.36 | 7.23 ± 0.10 | 2.55 |
| 1.5 | 7.02 | 9.90 ± 0.36 | 9.54 ± 0.10 | 2.52 |
| 2 | 9.36 | 9.90 ± 0.36 | 11.85 ± 0.11 | 2.50 |
| 3 | 14.04 | 9.91 ± 0.36 | 16.48 ± 0.12 | 2.44 |
| 5 | 23.39 | 9.91 ± 0.36 | 25.73 ± 0.15 | 2.34 |

Caída repartida en una capa que escala con rho_s (2.23 mm a 0.5 T, 0.22 mm a 5 T):
  0.25 mm a 0.5 T y 0.025 mm a 5 T: carga 8.65 ± 0.30 y 1.78 ± 0.22 W, relativa 20.5 ± 2.4 %; frente a la capa nominal, la carga a 0.5 T sube x1.12
  0.5 mm a 0.5 T y 0.05 mm a 5 T: carga 9.62 ± 0.33 y 1.90 ± 0.22 W, relativa 19.7 ± 2.1 %; frente a la capa nominal, la carga a 0.5 T sube x1.25
  1 mm a 0.5 T y 0.1 mm a 5 T: carga 11.30 ± 0.35 y 2.14 ± 0.24 W, relativa 18.9 ± 1.8 %; frente a la capa nominal, la carga a 0.5 T sube x1.46
  2 mm a 0.5 T y 0.25 mm a 5 T: carga 14.17 ± 0.39 y 2.97 ± 0.23 W, relativa 21.0 ± 1.6 %; frente a la capa nominal, la carga a 0.5 T sube x1.84

Corriente iónica del barril (caso base): 0.278 A; (m_i/m_e)^1/2 = 270
W puro: potencia neta I·V_c + Q = 725 + 7.7 = 733 W, 7.3 % de la descarga; bruta 1858 W, enfriamiento por emisión 1133 W
  último milímetro (con la cara): 181 A emitidos, que exigen al menos 0.67 A de corriente iónica (19 W con la energía de impacto del modelo); resto del barril: 41 A; densidad en la punta 364 A/cm², media del último milímetro 316 A/cm²
  I·V_c / Q con la misma corriente y el mismo V_c: Zheng et al. 2026, 5 mg/s: 21.8; Wu et al. 2020, 21 mg/s: 5.2; Zheng et al. 2021, 40 mg/s: 2.7
W toriado: potencia neta I·V_c + Q = 362 + 8.2 = 370 W, 3.7 % de la descarga; bruta 1045 W, enfriamiento por emisión 684 W
  último milímetro (con la cara): 144 A emitidos, que exigen al menos 0.53 A de corriente iónica (16 W con la energía de impacto del modelo); resto del barril: 78 A; densidad en la punta 276 A/cm², media del último milímetro 251 A/cm²
  I·V_c / Q con la misma corriente y el mismo V_c: Zheng et al. 2026, 5 mg/s: 10.2; Wu et al. 2020, 21 mg/s: 2.4; Zheng et al. 2021, 40 mg/s: 1.3

u_ci = 8.73 km/s; giroradio térmico (k_B T_i/m)^1/2/ω_ci: 1.58 mm a 0.5 T, 0.16 mm a 5 T; ω_ci Δt: 6.0e-04 a 0.5 T, 6.0e-03 a 5 T; campo en la punta 0.486 B0
L_c mínimo por J_max con el r_c adoptado: 2.61 cm; área de la cara 0.36 cm²; densidad media sobre el barril 33 A/cm²; masa del cátodo 21.8 g
