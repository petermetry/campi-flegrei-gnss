# Explainer: the concepts behind each step

A study guide for this project: what each step does, why, and the questions an interviewer is likely to ask.

## 1. The data: NGL `tenv3` files

* **What:** daily station positions (east, north, up) from GipsyX precise point positioning (PPP) at the
  Nevada Geodetic Laboratory, in the IGS20 reference frame.
* **Plate-fixed frames:** `EU` files have rigid Eurasian plate motion (about 2–3 cm/yr in ITRF) removed,
  so what's left is regional plus local deformation. Southern Italy still moves a few mm/yr relative to
  stable Eurasia. That's why the inversion estimates a uniform translation (and why ENAV, 32 km away, is
  included: it anchors that translation).
* **Formal sigmas** in the file assume white noise. Real GNSS noise is time-correlated (flicker plus
  random walk), so velocity uncertainties from a white-noise fit are too small by roughly 3–10×.
  *Likely question: "How would you do this properly?"* Estimate a noise model per station with MLE
  (Hector, or `est_noise`), or use the MIDAS velocity estimator for linear segments.

## 2. Trajectory model

`y(t) = S(t) + seasonal + Σ offsets + noise`

* **Why a spline and not a line?** The uplift rate changed by about 10× between 2005 and 2026. A linear
  model would be biased, and so would piecewise-linear models with hand-picked breakpoints.
* **P-spline:** a cubic B-spline basis with many knots plus a second-difference penalty on the
  coefficients (Eilers & Marx 1996). The penalty controls smoothness, so knot placement stops mattering.
  In data gaps the penalty makes the spline interpolate *linearly*. That's why epoch velocities are
  refused when an epoch boundary falls in a gap.
* **Velocity = S′(t):** analytical derivative of the B-spline basis. Its covariance is `D C Dᵀ`.
* **Covariance with a penalty:** the sandwich form `N⁻¹ AᵀWA N⁻¹`, where `N = AᵀWA + λP`, scaled by the
  a-posteriori variance factor.
* **Outliers:** iterative rejection at 4 robust sigmas (MAD × 1.4826).

## 3. Offsets: the antenna-height story

An error in the antenna metadata (antenna height, reference point or antenna/radome model) shifts the
*vertical* and leaves the horizontals almost untouched. LICO shows +246 mm at the antenna swap and
−219 mm seven months later, on the day NGL's antenna-height column for the station changes. Only the
vertical jumps, and it ends exactly at a metadata update: that's the signature of a metadata error, not
ground motion. The net +27 mm is the offset the new antenna really introduced, and it's kept as an
equipment step. Lessons:

* Never trust a public time series without looking at it.
* Use three offset sources: the equipment log, metadata changes, and data-driven detection.
* Earthquake steps: NGL's rule uses magnitude and *epicentral* distance. A 375 km deep M6 produces no
  static offset, so it's excluded explicitly (and documented in `config.toml`).

## 4. Mogi source

For a point pressure source at depth `d` in a homogeneous, isotropic, elastic half-space with Poisson's
ratio ν = 0.25:

```
u_z = (1-ν)/π · ΔV · d / R³        u_r = (1-ν)/π · ΔV · r / R³        R² = r² + d²
```

Things to be able to explain:

* `u_r / u_z = r / d`: far from the source, horizontal motion dominates. At 9 km from a 3 km deep
  source the radial motion is about 3× the vertical, which is why the rim stations' horizontals carry
  the information.
* Peak uplift is `(1-ν) ΔV / (π d²)`. The *same* rim data can be fit by a shallow, small source or a
  deep, large one. That's the **depth–volume trade-off** in Fig. 5. Only near-field data (POIS) breaks it.
* ΔV here is the volume change of the *source cavity*, not the erupted or intruded volume. For
  compressible magma or fluids the two differ.
* Alternatives: McTigue (finite sphere), Okada (rectangular dislocation, e.g. a sill), Fialko
  (penny-shaped crack), Yang (prolate spheroid). Topography corrections (Williams & Wadge) matter
  when relief is comparable to source depth. Here it isn't (stations below 0.3 km a.s.l.).

## 5. Inversion and uncertainty

* Weighted non-linear least squares (`scipy.optimize.least_squares`, trust region reflective, with
  bounds) and multi-start initial guesses, because the depth–volume valley has a flat bottom.
* **Monte Carlo:** perturb the data with their (χ²-scaled) sigmas and re-invert 400 times. This gives
  non-Gaussian, asymmetric uncertainties, which the linearised covariance cannot.
* **χ²/dof ≈ 1** means the residuals are consistent with the assumed errors. That says the model is
  *adequate for these data*, not that it's *correct*.

## 6. Rim-to-centre reconstruction and effective depth

* Radial displacement at the rim divided by `g_r = r d² / (r² + d²)^1.5` gives the implied peak uplift,
  for a fixed geometry.
* If the true source becomes shallower or flatter, the rim sees less of the central uplift, so the ratio
  falls. Solving the ratio for `d` gives an *effective* depth: 2.7 km (2005–2019), then about 2 km
  (2019–2026).
* *Likely question: "Is the source really getting shallower?"* Possible. Other explanations would
  produce the same ratio change: a sill-like source flattening the deformation, hydrothermal
  pressurisation in the shallow aquifer, or changing crustal rigidity. GNSS from the rim alone can't
  separate them. InSAR (EGMS or Sentinel-1) over the whole caldera is the obvious next dataset.

## 7. Engineering choices

* Config-driven pipeline (`config.toml`), with downloads cached and re-running in about 15 s.
* Unit tests check the physics (closed-form peak uplift, radial symmetry, `u_r/u_z = r/d`), recovery
  of synthetic sources and offsets, and the parsers on real file fixtures.
* Validation data (INGV numbers) is never used in fitting, only in comparison. That separation is the
  point.
