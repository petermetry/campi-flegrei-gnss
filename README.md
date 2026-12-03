# Campi Flegrei from the rim: GNSS geodesy of an accelerating caldera

Campi Flegrei, the caldera under Pozzuoli and western Naples, has risen by about **1.7 m since 2005**.
The GNSS stations that publish open daily positions mostly sit on the caldera rim, 9–14 km from the
centre, where the vertical signal is only a few mm/yr. This project asks:

> **How much can open GNSS data from the rim tell us about what is happening at the centre?**

It turns out to be quite a lot. Using only horizontal motion 9–14 km away, stations in three different
directions independently reconstruct the central uplift history. When the reconstruction is compared with what INGV measures at
Rione Terra, the comparison shows the deformation source getting effectively shallower over time.

![Implied central uplift](results/figures/fig2_implied_cumulative_uplift.png)

## Key results

| | |
|---|---|
| **Source geometry (2016–2018)** | Mogi point source **3.2 ± 0.4 km** deep, **0.7 km** from Rione Terra, ΔV = 2.7 ± 0.6 × 10⁶ m³/yr, χ²/dof = 1.0 (5 stations incl. POIS 2.3 km from the centre) |
| **Central uplift reconstructed from the rim** | 1.08–1.17 m since 2005 from LICO, IPRO and FRUL (three directions, 9–11 km away) |
| **Check against measured uplift** | INGV measures ~65 cm by Dec 2019 and 168.5 cm by Aug 2026 at Rione Terra. The rim reconstruction gets **~85 %** of the first number but only **~65 %** of the second |
| **Effective source depth** | Rim-displacement ÷ central-uplift ratios give **2.7 km** (2005–2019), **1.8–2.1 km** (2019–2026) and **1.7–1.9 km** (2025–2026), consistent across stations |
| **Data quality catch** | NGL's published LICO series carries a **spurious +22 cm vertical jump** for seven months (Dec 2022–Jul 2023). ENAV (+14 cm, 2023) and IPRO (+8 cm, 2023–24) show the same pattern. The jump starts at an antenna swap and ends exactly when the station's antenna metadata is updated, which points to a metadata error. The pipeline detects and removes it |

The depth trend should be read as an *effective* depth for a point source in a uniform elastic
half-space. A shallowing, more sill-like or hydrothermal source would produce the same signature:
deformation becoming more concentrated at the centre relative to the rim.

## Data

* **GNSS**: daily positions from the [Nevada Geodetic Laboratory](https://geodesy.unr.edu) (GipsyX PPP, IGS20,
  Eurasia-fixed `tenv3`), 2004 to Nov 2026, for the 8 stations within 14 km of Rione Terra plus a far-field
  station (ENAV, 32 km). The INGV network station at Rione Terra itself (RITE) is not in the open archive.
* **Reference values** (used only for validation, never for fitting): uplift at Rione Terra from
  [De Martino et al. 2021](https://doi.org/10.3390/rs13142725) and INGV Osservatorio Vesuviano bulletins
  ([Dec 2025](https://www.ov.ingv.it/index.php/monitoraggio-e-infrastrutture/bollettini-tutti/bollett-mensili-cf/anno-2025-3/1921-bollettino-mensile-campi-flegrei-2025-12/file),
  [Jan 2026](https://www.ov.ingv.it/index.php/monitoraggio-e-infrastrutture/bollettini-tutti/bollettini-web-riassuntivi/campi-flegrei-web/anno-2026-5/1997-bollettinoweb-cf-2026-gennaio/file),
  [Apr 2026](https://www.ov.ingv.it/index.php/monitoraggio-e-infrastrutture/bollettini-tutti/bollett-mensili-cf/anno-2026-2/1966-bollettino-mensile-campi-flegrei-2026-04/file),
  [Jul 2026](https://www.ov.ingv.it/index.php/monitoraggio-e-infrastrutture/bollettini-tutti/boll-sett-flegrei/anno-2026/1994-bollettino-flegrei-2026-07-21/file),
  [Aug 2026](https://www.ov.ingv.it/index.php/monitoraggio-e-infrastrutture/bollettini-tutti/bollettini-web-riassuntivi/campi-flegrei-web/anno-2026-5/1994-bollettinoweb-cf-2026-agosto/file)).

## Method

1. **Trajectory model per station and component.** A penalised cubic B-spline (P-spline, 0.25-yr knots)
   for the non-linear secular motion, plus annual and semi-annual terms and Heaviside offsets, fitted by
   weighted least squares with iterative MAD-based outlier rejection
   ([`timeseries.py`](src/cfgnss/timeseries.py)). Velocity is the analytical derivative of the spline, so
   no arbitrary moving windows are needed.
2. **Offsets from three sources.** These are NGL's equipment log, antenna-height changes in the station
   metadata, and a detector that scans residuals for jumps using 45-day medians either side. NGL flags the
   2026-03-09 M6.0 under the Gulf of Naples as a candidate step because of its magnitude and epicentral
   distance. It was 375 km deep, so the pipeline ignores it on purpose.
3. **Epoch velocities.** These are mean velocities between two dates from the spline. A station is
   used only if it has data on at least 70% of the days in the window, with no gap at either end, so
   nothing relies on interpolating across a gap.
4. **Mogi inversion** ([`mogi.py`](src/cfgnss/mogi.py)) for source position, depth and volume rate,
   plus a uniform horizontal translation that absorbs residual regional (Apennine–Tyrrhenian) motion in
   the Eurasia frame. Data uncertainties have floors of 1.0 (horizontal) and 2.5 (vertical) mm/yr because
   formal white-noise errors are optimistic. Uncertainties come from 400 Monte Carlo re-inversions, and
   the depth–volume misfit is mapped on a grid.
5. **Rim-to-centre reconstruction.** Each station's horizontal motion is projected onto the radial
   direction from the source, then divided by the Mogi radial-to-peak-uplift ratio. Segments after gaps
   longer than a year are aligned to the other stations, because their absolute level can't be recovered.
6. **Effective depth.** For each period with a published central uplift, solve
   `u_r(r) / u_z(r_RITE) = observed ratio` for depth, with a Monte Carlo over both inputs.

## Results

**Data cleaning.** LICO jumps up about 25 cm at the antenna swap of 16 Dec 2022 and back down 22 cm on
11 Jul 2023, the day NGL's antenna metadata for the station changes. A plain linear fit would turn this
into a large fake vertical rate.

![Offset QA](results/figures/fig1_offset_qa.png)

**Geometry while a near-field station existed (2016–2018).** The POIS station, 2.3 km from the centre,
pins the source. Its residual is under 1 mm/yr, and the misfit valley (Fig. 5, left) is closed.

![Inversions](results/figures/fig4_mogi_inversions.png)

**Rim-only epochs can't resolve depth.** For 2023–2025, the same inversion without POIS spreads along the
classic depth–volume trade-off from 0.5 to 5 km (Fig. 5, right). That's why later epochs reuse the
2016–2018 geometry and only estimate the volume rate.

![Trade-off](results/figures/fig5_depth_volume_tradeoff.png)

**Rates.** Up to 2019 the rim reconstruction recovers about 85% of the measured uplift. Since 2025 the
implied central rates (about 6–8 mm/month) fall well short of INGV's published 10–30 mm/month. The
shortfall is similar in every direction, so it comes from the source geometry, not from noise at a single
station.

![Rates](results/figures/fig3_implied_uplift_rate.png)

![Effective depth](results/figures/fig6_effective_depth.png)

All numbers are in [`results/summary.md`](results/summary.md), with machine-readable outputs in `results/*.csv|json`.

## Limitations

* Mogi assumes a point source in a homogeneous elastic half-space with a flat surface. Campi Flegrei
  has layered, fluid-rich crust and was likely deformed by a more complex (sill-like/hydrothermal)
  source. Depths here are *effective* depths.
* Formal errors from daily white-noise weights underestimate time-correlated (flicker) noise. Floors and
  χ² scaling partly compensate. A full noise analysis (e.g. with Hector) would be the next step.
* Spline velocities are less reliable in the last ~3 months of each series (end effect), and are shown
  dotted.
* IPRO's 2023 data after its 5-year outage contains several jumps that are treated as instrumental.

## Reproduce

```bash
conda env create -f environment.yml      # or: pip install -e ".[test]"
conda activate cfgnss
python -m cfgnss                          # downloads ~10 MB from NGL, ~15 s to run
pytest                                    # 10 unit tests (Mogi physics, trajectory model, parsers)
```

All choices (stations, epochs, thresholds) live in [`config.toml`](config.toml).

```
src/cfgnss/   io.py (NGL download/parse) · timeseries.py (P-spline trajectory, offset detection)
              mogi.py (forward model, inversion, Monte Carlo) · geo.py · plotting.py · pipeline.py
tests/        unit tests with synthetic data and real-file fixtures
results/      figures, CSV/JSON outputs, summary.md
docs/         explainer.md: the concepts behind each step
```

## References

Blewitt, Hammond & Kreemer (2018), *Eos* 99 · Mogi (1958), *Bull. Earthq. Res. Inst.* 36 · Eilers & Marx
(1996), *Stat. Sci.* 11 · De Martino et al. (2021), *Remote Sens.* 13, 2725 · INGV-OV surveillance bulletins
(2025–2026) · Wessel & Smith (1996), GSHHG shoreline.
