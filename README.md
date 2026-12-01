# Rice Calendar and Area in Peru from Satellite Imagery

Near-real-time monitoring of rice campaigns in Peru with free Sentinel-2 and Sentinel-1 imagery, validated against official MIDAGRI statistics. Official sowing and harvest figures arrive with a lag of several months; this pipeline sees each campaign while it happens.

Code comments are in Spanish; this README is the English entry point.

![Official sowing vs satellite emergence](03_analisis/figuras/siembras_vs_satelite.png)

## Main findings (north coast of Peru, Chira and Tumbes valleys)

- **Calendar.** From eight plots verified with field photos and cadastre, the pipeline reconstructs **135 complete campaigns, 2018-2026**. The observed calendar matches the official one in all 34 comparable campaigns: satellite emergence comes about 17 days after recorded sowing, and the end of the campaign about 12 days before harvest.
- **Forecasting the end of a campaign.** Using only the duration of past campaigns, the end of an ongoing campaign is projected with a mean absolute error of **7.5 days, out of sample**.
- **Area.** Applied pixel by pixel within district boundaries, with no calibration, the same rule gives rice area per campaign within **4% on average** of official sown area across twelve campaigns, 2018 to early 2024.
- **Divergence after the 2024 water crisis.** In the Chira valley, official statistics record about one fifth less area, while the satellite sees no reduction.
- **Timeliness.** The campaign that started in August 2026 was visible, with its size, **three to four months** before official statistics recorded it.
- **What did not work** is documented too, including using radar alone to count hectares.

![Observed rice calendar](03_analisis/figuras/calendario_arroz_historico.png)

## Method

| Step | What it does | Script |
|---|---|---|
| Plot time series | Decadal NDRE and NDVI (red-edge index) per plot from Sentinel-2 L2A, cloud-masked | `fenologias_cafe.py --cultivo arroz` |
| Phase rules | A campaign starts when NDRE crosses 0.30 upward, peaks at 0.50 or more, and ends when it falls back below 0.30 within 45 to 165 days | `fenologia_heuristica.py` |
| Flooding | Sentinel-1 VV backscatter below -15 dB (monthly 25th percentile) in the emergence month or the two before: separates paddy rice from other short-cycle crops | `serie_sentinel1.py`, `mapa_inundacion_s1.py` |
| Area | Same rule applied to every 20 m pixel in fortnightly composites; hectares counted by emergence date, district and semester | `superficie_arroz.py` |
| Scaling up | Coarse 100 m sweep of a department, then tiles of up to 20 km where rice appears | `teselas_arroz.py`, `cobertura_teselas.py` |
| Official data | MIDAGRI monthly bulletins (El Agro en Cifras) and district-level pivot-cache extraction (3.1 million records) | `siembras_siea.py`, `extraer_dinamica_midagri.py`, `oficial_midagri.py` |
| Validation and forecasts | Satellite vs official calendar and area, out-of-sample projection of campaign ends, production | `contraste_midagri.py`, `figura_linea_base.py`, `figura_proyeccion_campanas.py`, `produccion_arroz.py` |

## Data

- **Sentinel-2 L2A and Sentinel-1 GRD** through the Sentinel Hub Statistical and Process APIs. Works with the free Copernicus Data Space Ecosystem quota (30,000 processing units per month) or with Planet Insights Platform.
- **MIDAGRI-SIEA** official sowing, harvest and production (public). District-level series for the pilot valleys and regional monthly sowing are included in `02_datos/procesados/`.
- **INEI** district and department boundaries (simplified GeoJSON, included).
- Field ground-truth plots and cadastral parcels are **not** published to protect farmers' privacy. `preparar_parcelas_arroz.py` documents the expected input format.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # add your Copernicus or Planet OAuth client
```

Examples, from the repository root:

```bash
# Area by district and semester, Chira valley
python 02_datos/scripts/superficie_arroz.py --zonas distritos_chira --desde 2017-12-25 --hasta 2026-11-30 --mascara suelo --pendiente_max 5 --sierra_seca

# A whole department: coarse sweep, tile selection, fine series
python 02_datos/scripts/superficie_arroz.py --zonas san_martin --res 100 --desde 2024-07-01 --hasta 2026-11-30 --sin_radar --guardar_mascara --output 03_analisis/superficie_arroz/san_martin
python 02_datos/scripts/teselas_arroz.py 03_analisis/superficie_arroz/san_martin/mascara_arroz_san_martin_100m.npz

# Official MIDAGRI sowing from the monthly bulletins
python 02_datos/scripts/siembras_siea.py
```

Each script documents its options in its docstring (`python <script> --help`). A cached run can be re-analyzed without spending processing units (`--solo_cache`).

## Repository structure

```
02_datos/
  scripts/            pipeline (Python); fuentes/ holds the Barlow Condensed fonts (SIL Open Font License)
  procesados/         official MIDAGRI series for the pilot areas and INEI boundaries
03_analisis/
  figuras/            main figures
```

## Status and related work

Working paper in progress: *El calendario y la superficie del arroz vistos desde el satélite* (Rosas and Alva). A companion tool for perennial crops lives in [ndre-fenologia-codigo](https://github.com/JonathanRosasV/ndre-fenologia-codigo).

## Authors

Jonathan Rosas and Fritz Alva. [LinkedIn](https://www.linkedin.com/in/percyjrosas)
