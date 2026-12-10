# Project citations & reference library

Everything the Glasair III VG study leans on, with where each source is used.
Local copies (where downloaded) live in `validation/nasa/` and `ref/`.

## Vortex generator theory & design guidance

| Citation | Use in project | Link / location |
|---|---|---|
| Lin, J.C., *Review of Research on Low-Profile Vortex Generators to Control Boundary-Layer Separation*, Progress in Aerospace Sciences 38 (2002) 389-420; NASA Langley. | THE design-guidance anchor (cited in the project spec): place VGs 5-10 vane-heights upstream of a relatively fixed separation onset; low-profile h = 0.1-0.5 delta vs conventional h = delta; drag trade. | [NTRS 20030000983](https://ntrs.nasa.gov/citations/20030000983) — not yet downloaded |
| Wentz, W.H. & Seetharam, H.C. (Wichita State, NASA grant), VG tests on the GA(W)-1 airfoil. | Closest experimental VG-on/off anchor for this airfoil family (GA(W)-1 = 17% sibling of our GA(W)-2): VGs suppressed separation, raised lift-curve slope and Clmax, but LOWERED the stall angle — the stall is reshaped, not just postponed. | TO ACQUIRE — find the specific WSU/NASA CR and add to validation/nasa/ |
| *Experimental Study on the Effect of Vortex Generator on the Aerodynamic Characteristics of NASA LS-0417 Airfoil*, Applied Mechanics and Materials 758 (2015). | Modern VG-on-GA(W)-1 experiment; secondary corroboration. | [scientific.net AMM.758.63](https://www.scientific.net/AMM.758.63) |
| Strausak, V., *Vortex Generators in Practical Testing*, IE Impulse #74 (Jan 2021), pp. 7-9 (Igo Etrich Club Austria; machine-translated). | Flight-proven recipe on a Lancair Legacy (same problem class): wing VGs at 7% chord, 50 mm pitch outboard / 90 mm inboard, 15 deg vanes, counter-rotating; elevator VGs 100 mm ahead of hinge, 30 mm pitch. Stall -22%, full aileron authority to the stall. Centers of all our sweep ranges. | `ref/Impulse74_Translated.pdf` (+ .txt extraction) |

## Airfoil & aircraft data

| Citation | Use in project | Link / location |
|---|---|---|
| McGhee, R.J. & Beasley, W.D., *Effects of Thickness on the Aerodynamic Characteristics of an Initial Low-Speed Family of Airfoils for General Aviation Applications*, NASA TM X-72843. | Primary clean-section experimental anchor: LS(1)-0413 lift curves at Re 2.2/4.3/6.4e6 (fixed transition). Digitized into `validation/nasa/digitized/`. | `validation/nasa/NASA_TMX72843_thickness_effects_GAW_family.pdf` ([NTRS 19790004829](https://ntrs.nasa.gov/citations/19790004829)) |
| Wentz, W.H., *Wind Tunnel Tests of the GA(W)-2 Airfoil with 20% Aileron, 25% Slotted Flap, 30% Fowler Flap and 10% Slot-Lip Spoiler*, NASA CR-145139 / WSU AR 76-2 (1977). | Deflected-aileron experimental anchor — the Glasair aileron measures 19.87% chord on this exact section. Basic lift curve digitized; aileron series digitization deferred. | `validation/nasa/NASA_GAW2_aileron_flap_spoiler.pdf` ([NTRS 19790001850](https://ntrs.nasa.gov/citations/19790001850)) |
| McGhee, R.J. & Beasley, W.D., *Low-Speed Wind Tunnel Results for a Modified 13-Percent-Thick Airfoil*, NASA. | Backup if the as-built wing deviates from the published section (VT slides cite t/c = 12.5% vs published 13%). | `validation/nasa/NASA_modified_13pct_airfoil.pdf` ([NTRS 19790016789](https://ntrs.nasa.gov/citations/19790016789)) |
| UIUC Airfoil Coordinates Database, LS(1)-0413 (GA(W)-2). | Committed section coordinates (`geometry/ls413.dat`). | [ls413.dat](https://m-selig.ae.illinois.edu/ads/coord/ls413.dat) · [reference index](https://m-selig.ae.illinois.edu/ads/ref/ls0413_ref.html) |
| Carobine, A., Fitzwater, R., Jackson, D., *Glasair III* analysis slides, Virginia Tech (2005-03-30). | Aircraft-level data: weights, areas, performance, stability; several values superseded by DXF measurement. | `ref/virginia_tech_GlassairIII.pdf` (+ .txt) |
| Stoddard-Hamilton Glasair III factory 3-view, drawing rev G (1990-04-26); owner-converted DXFs. | Measured planform truth: chords, taper, aileron/elevator/rudder geometry, hinge lines (see `geometry/dxf/measured.yaml`, extracted by `scripts/measure_dxf.py`). | `ref/Glasair-III-3-View-Drawing.{pdf,dwg,ai}`, `geometry/dxf/glasair_{top,side,front}view.dxf` |

## Tools & solvers

| Citation | Use in project | Link |
|---|---|---|
| Lehmann, M., *FluidX3D* (LBM, OpenCL), v3.7. | Active GPU solver arm (visual/qualitative; FP32/FP16S). Custom Glasair setup in `gpu/fluidx3d/`. Non-commercial license. | [github.com/ProjectPhysX/FluidX3D](https://github.com/ProjectPhysX/FluidX3D) |
| OpenFOAM v2506 (ESI/OpenCFD). | Parked wall-resolved RANS pipeline (kOmegaSSTLM transition); pinned in aircraft.yaml. | [openfoam.com](https://www.openfoam.com/news/main-news/openfoam-v2506) |
| Drela, M., *XFOIL* 6.99 (MIT). | 2D panel/e^N baseline polars (`validation/xfoil/`); binary provenance in `tools/xfoil/SOURCE.md`. | [web.mit.edu/drela/Public/web/xfoil](https://web.mit.edu/drela/Public/web/xfoil/) |
| Jirasek, A., jBAY vane source-term model (AIAA J. Aircraft 2005). | Planned VG model for the RANS pipeline (spec milestone M2, not yet built). | TO ACQUIRE at M2 |

## GPU-CFD landscape (evaluated 2026-06-11/12, decisions in docs/BACKLOG.md)

| Source | Verdict |
|---|---|
| [RapidCFD (SimFlowCFD)](https://github.com/SimFlowCFD/RapidCFD-dev) | Rejected for this study: no transition model (verified in source), 12-year-old base. Parked: cloned in WSL, sm_120-patched, CUDA 12.9 installed. |
| NVIDIA/ESI AmgX + PETSc4FOAM + FOAM2CSR (8th OpenFOAM Conference; Martineau, Posey, Spiga 2020) | Candidate pressure-solve offload at Phase-3 mesh sizes (~4-8x on the linear solve, ~2-3x wallclock, case dependent). |
| gpuFOAM / stdpar porting (Hartree Centre et al.) | Watch item: mainline OpenFOAM GPU offload targeting ~v2606. |
| Dickenmann, N., *Fifteen Years of FP64 Segmentation...* (blog, 2026-02-18) | Context for consumer-GPU FP64 limits and Ozaki-scheme emulation (GEMM-only — not applicable to sparse CFD). |

## FoilCFD additions

References adopted for the FoilCFD CUDA lattice-Boltzmann solver. The Esoteric
Pull / Esoteric Push and FP16 number-format papers below directly inform the
FoilCFD plan section-11 `load_f()/store_f()` accessor design: population access
is funneled through one accessor pair from day one so that FP16 storage with
FP32 compute, and a later in-place (AA/Esoteric) streaming upgrade, are each a
typedef/index-function swap rather than a kernel rewrite.

| Citation | Use in FoilCFD |
|---|---|
| Lehmann, M.: *Esoteric Pull and Esoteric Push: Two Simple In-Place Streaming Schemes for the Lattice Boltzmann Method on GPUs.* Computation 10, 92 (2022). | In-place streaming scheme (halves population memory vs ping-pong); target of the stretch upgrade behind the section-11 accessors. |
| Lehmann, M., Krause, M., Amati, G., Sega, M., Harting, J., Gekle, S.: *Accuracy and performance of the lattice Boltzmann method with 64-bit, 32-bit, and customized 16-bit number formats.* Phys. Rev. E 106, 015308 (2022). | Justifies FP16 population *storage* with FP32 *compute* (~2x bandwidth win at acceptable accuracy); the reason the accessors exist. |
| Lehmann, M.: *Computational study of microplastic transport at the water-air interface with a memory-optimized lattice Boltzmann method.* PhD thesis (2023). | Consolidated reference for the memory-optimized GPU LBM techniques (formats + in-place streaming) used above. |
| Lehmann, M.: *Combined scientific CFD simulation and interactive raytracing with OpenCL.* IWOCL'22 (2022). | Pattern for fusing a live renderer with a running GPU LBM solver (FoilCFD's CUDA-GL interop visualizer). |
| Lehmann, M.: *High Performance Free Surface LBM on GPUs.* Master's thesis (2019). | Background on GPU LBM kernel structure and performance characteristics. |
| Wendt, B.J.: *Initial Circulation and Peak Vorticity Behavior of Vortices Shed from Airfoil Vortex Generators.* NASA/CR-2001-211144 (2001). | Source of the shed-circulation correlation behind the vortex-strength audit (`geom/vg_audit.h`): Gamma = k1 alpha V c tanh(k3 h/delta) / (1 + k2/AR), AR = 8h/(pi c), k1 = 1.61, k2 = 0.48, k3 = 1.41. The audit compares the LBM's measured crossflow circulation against this prediction as the resolved-vane honesty meter. |
| Dudek, J.C.: *An Empirical Model for Vane-Type Vortex Generators in a Navier-Stokes Code.* AIAA-2005-1003 / AIAA Journal 44(8) (2006). | Implementation-grade statement of the Wendt correlation (Eq. 3) and its validity ranges (0.13 < h/c < 2.62, 0.12 < h/delta < 2.60); the constants in `vg_audit.cpp` follow this paper. |
| Asmuth, H., Olivares-Espinosa, H., Nilsson, K., Ivanell, S.: *Wall-modeled lattice Boltzmann large-eddy simulation of neutral atmospheric boundary layers.* Phys. Fluids 33, 105111 (2021). | The inverse momentum exchange method (iMEM): enforcing a wall-function shear stress by prescribing a slip velocity on bounce-back links, without eddy-viscosity reconstruction — the design FoilCFD's wall model (`sim/lbm_wallmodel.cuh`, `sim/wall_model.h`) follows. |
| Ponsin, J., Lozano, C.: *Wall boundary conditions for Lattice Boltzmann simulations of turbulent flows with wall functions.* (INTA, 2025; DOI 10.1063/5.0283930). | Systematic comparison showing slip-velocity bounce-back wall functions beat regularized reconstructions on accuracy and grid-coarsening robustness — the evidence basis for choosing the bounce-back family. |
| Reichardt, H.: *Vollständige Darstellung der turbulenten Geschwindigkeitsverteilung in glatten Leitungen.* ZAMM 31 (1951). | The all-y+ law of the wall the wall model's Newton solve inverts (kappa = 0.41, C = 7.8 — smooth from the viscous sublayer through the log layer, needed because first-cell y+ spans ~1 to ~300 along the chord). |
| Flamm, M.H., Kalal, Z.: *Near-wall resolution and wall modeling for lattice Boltzmann simulations of mechanically agitated vessels.* Chem. Eng. Sci. 264, 118172 (2022). | Evidence that high-Re LBM WITHOUT a wall model mispredicts wall-driven flow wholesale (premature jet detachment) unless resolution is extreme — the motivating failure mode for adding the wall function. |
| van Driest, E.R.: *On turbulent flow near a wall.* J. Aeronaut. Sci. 23(11), 1007-1011 (1956). | The damped mixing length l = kappa y (1 - e^(-y+/26)). Tried as the first fluid layer's eddy viscosity (in its equilibrium form kappa u_tau y (1 - e^(-y+/26))^2, and as a damping of the Smagorinsky length) and withdrawn: at the tau floor either one lowers the wall cells' dissipation below what keeps them stable (`sim/lbm_core.cu`, the note after the Smagorinsky term). |
| Malaspinas, O., Sagaut, P.: *Wall model for large-eddy simulation based on the lattice Boltzmann method.* J. Comput. Phys. 275, 25-40 (2014). | LBM wall-modelled LES that sets the first off-wall node's eddy viscosity from the van Driest mixing length; it relies on a relaxation time that carries the physical viscosity. FoilCFD's library runs real air at the tau floor (0.5005) instead, where the strain-adaptive Smagorinsky term is what bounds the grid Reynolds number at the wall, so its walls follow iMEM (Asmuth et al. 2021) with no eddy viscosity of their own. |
| Filippova, O., Hänel, D.: *Grid Refinement for Lattice-BGK Models.* J. Comput. Phys. 147(1), 219-228 (1998); DOI 10.1006/jcph.1998.6089. | The original equilibrium/non-equilibrium split at a refinement interface: feq transfers unchanged (continuity of rho,u), fneq is rescaled by the tau-ratio to keep the viscous stress continuous — the family the FoilCFD coupling (`sim/lbm_refine.cu`) belongs to. |
| Dupuis, A., Chopard, B.: *Theory and applications of an alternative lattice Boltzmann grid refinement algorithm.* Phys. Rev. E 67, 066707 (2003); DOI 10.1103/PhysRevE.67.066707. | The fneq rescale the fill/restrict kernels use, `neqScale = tau_f/(m*tau_c)` and its inverse, valid for all tau (rescale-before-collision) — needed because the Smagorinsky tau varies cell-to-cell. |
| Latt, J., Chopard, B.: *Lattice Boltzmann method with regularized pre-collision distribution functions.* Math. Comput. Simul. 72(2-4), 165-168 (2006); DOI 10.1016/j.matcom.2006.05.017. | The interface fneq REGULARIZATION (`regularizeFneq()` in `sim/lbm_refine.cu`): project fneq onto the second-order Hermite/stress space, fneq_q = (w_q/2cs^4) Q_q:Pi_neq (their Eq. 10), discarding the non-hydrodynamic ghost moments that become the interface speckle. Conserves mass and momentum exactly. |
| Lagrava, D., Malaspinas, O., Latt, J., Chopard, B.: *Advances in multi-domain lattice Boltzmann grid refinement.* J. Comput. Phys. 231(14), 4808-4822 (2012); DOI 10.1016/j.jcp.2012.03.015. | The 1/19 box filter on fneq during fine->coarse restriction (their Eq. 33, fneq only): averaging fneq over the node + 18 lattice neighbours stops fine-grid structures polluting the coarse grid — the change that makes the nested (high-ratio) VG patch stable instead of divergent. |
| Astoul, T., Wissocq, G., Boussuge, J.-F., Sengissen, A., Sagaut, P.: *Analysis and reduction of spurious noise generated at grid refinement interfaces with the lattice Boltzmann method.* J. Comput. Phys. 418, 109645 (2020); DOI 10.1016/j.jcp.2020.109645. | Diagnosis behind the two fixes above: the interface vortex/speckle signature is aliasing energy dumped into non-hydrodynamic ghost modes at the resolution jump — a collision/reconstruction problem, not a geometry one. Justifies regularizing + filtering fneq rather than chasing a sharper interpolation. |
| Bouzidi, M., Firdaouss, M., Lallemand, P.: *Momentum transfer of a Boltzmann-lattice fluid with boundaries.* Phys. Fluids 13(11), 3452-3459 (2001); DOI 10.1063/1.1399290. | The interpolated bounce-back (q-LIBB) scheme behind sub-cell-precise VG vane surfaces (`buildVaneQLinks` + the Bouzidi branch in `lbm_core.cu`): store the true link-cut fraction q and interpolate the reflected population to that position (two-branch linear; q>=1/2 single-node, q<1/2 two-node) instead of snapping the wall to q=0.5. Stair-stepping gone at the same resolution. |
| Yu, D., Mei, R., Luo, L.-S., Shyy, W.: *Viscous flow computations with the method of lattice Boltzmann equation.* Prog. Aerospace Sci. 39(5), 329-367 (2003); DOI 10.1016/S0376-0421(03)00003-4. | The "unified" single-branch interpolated boundary treatment (smooths Bouzidi's q-branch discontinuity); evaluated as the alternative to the two-branch form. |
| Mei, R., Luo, L.-S., Shyy, W.: *An accurate curved boundary treatment in the lattice Boltzmann method.* J. Comput. Phys. 155(2), 307-330 (1999); DOI 10.1006/jcph.1999.6334. | The Filippova-Hanel fictitious-equilibrium curved-wall scheme with the chi blend; documented as the LESS stable choice near tau=0.5 (its chi denominators blow up), so deliberately NOT used for this tau-clamped solver. |
| Ginzburg, I., d'Humieres, D.: *Multireflection boundary conditions for lattice Boltzmann models.* Phys. Rev. E 68, 066614 (2003); DOI 10.1103/PhysRevE.68.066614. | The TRT-consistent link-wise wall closure: applying the q-correction to the anti-symmetric population makes the wall location viscosity-independent. |
| Ginzburg, I., Verhaeghe, F., d'Humieres, D.: *Two-relaxation-time lattice Boltzmann scheme: about parametrization, velocity, pressure and mixed boundary conditions.* Commun. Comput. Phys. 3(2), 427-478 (2008). | The TRT "magic parameter" Lambda = 3/16 (the solver's `kTRTMagicLambda`) that pins simple bounce-back to exactly q=0.5 independent of viscosity — the reason q-LIBB inherits viscosity-independent wall location here. |
| Zhao, W., Yong, W.-A.: *Single-node second-order boundary schemes for the lattice Boltzmann method.* J. Comput. Phys. 329, 1-15 (2017); DOI 10.1016/j.jcp.2016.10.049. | The single-node second-order scheme held in reserve for the very thinnest vanes (where the two-node Bouzidi branch has no fluid neighbour); v1 falls back to plain half-way bounce-back on those links instead. |

### Graded refinement: buffer width, seam placement & cascade (added 2026-06-16)

References adopted for the graded-refinement work (`docs/CITATIONS.md` plan;
`sim/lbm_refine.cu`, the N-level cascade in `sim/lbm_solver.cpp`). All DOIs/arXiv
ids verified against Crossref + arXiv 2026-06-16.

| Citation | Use in FoilCFD |
|---|---|
| Gendre, F., Ricot, D., Fritz, G., Sagaut, P.: *Grid refinement for aeroacoustics in the lattice Boltzmann method: A directional splitting approach.* Phys. Rev. E 96(2), 023311 (2017); DOI 10.1103/PhysRevE.96.023311. | Mechanism behind the Q-criterion **seam-placement sensor**: spurious density/acoustic error is generated when a *vortex* crosses a doubling interface (the convected-vortex case, not the acoustic-pulse case). Justifies keeping every refinement seam OUT of the energetic VG near-wake and in smooth flow — the likely root cause of the reported nested-patch divergence. |
| Berger, M.J., Colella, P.: *Local Adaptive Mesh Refinement for Shock Hydrodynamics.* J. Comput. Phys. 82(1), 64-84 (1989); DOI 10.1016/0021-9991(89)90035-1. | The FVM origin of the **proper-nesting + buffer-zone** rule the cascade's auto-placer enforces: fine patches sit interior to their parent by a buffer sized so a disturbance cannot traverse it between regrids. The transferable justification for the configurable >=8-cell min-buffer (vs the ~6-cell algorithmic floor). |
| Schornbaum, F., Rüde, U.: *Massively Parallel Algorithms for the Lattice Boltzmann Method on Non-uniform Grids.* SIAM J. Sci. Comput. 38(2), C96-C126 (2016); DOI 10.1137/15M1035240; arXiv:1508.07982. | The canonical block-structured (octree) LBM refinement: strict **2:1 balance** (neighbouring blocks differ by at most one level) + a one-cell overlap layer filled by interpolation each coarse step. The architectural invariant the N-level 2x cascade enforces, and the evidence that large resolution changes are built by STACKING factor-2 levels, never one big jump or a non-integer ratio. |
| Bellotti, T., Gouarin, L., Graille, B., Massot, M.: *Multidimensional fully adaptive lattice Boltzmann methods with error control based on multiresolution analysis.* J. Comput. Phys. 471, 111670 (2022); DOI 10.1016/j.jcp.2022.111670; arXiv:2103.02903. | Wavelet-multiresolution LBM with rigorous error control — the principled "many nested dyadic levels" formalism. Confirms graded refinement = stacked factor-2 levels (NOT a continuous ratio), supporting the cascade design. |
| Bellotti, T., Gouarin, L., Graille, B., Massot, M.: *Does the multiresolution lattice Boltzmann method allow to deal with waves passing through mesh jumps?* C. R. Math. 360(G7), 761-769 (2022); DOI 10.5802/crmath.319; arXiv:2105.12609. | Shows reflected-wave amplitude at a mesh jump is **O(Δx_fine⁴)** for a well-built multiresolution scheme — interface noise falls steeply as the interface neighbourhood is refined. Quantifies the payoff of the cascade (each 2x seam carries ~16x less reflected energy than the current single 4x jump). |

### Virtual transition strip (boundary-layer trip) — Phase 3 (added 2026-06-16)

| Citation | Use in FoilCFD |
|---|---|
| Xue, X., Yao, H.-D., Davidson, L.: *Synthetic turbulence generator for lattice Boltzmann method at the interface between RANS and LES.* Phys. Fluids 34(5), 055118 (2022); DOI 10.1063/5.0090641; arXiv:2205.02774. | THE template for the **STG transition strip**: inject synthetic velocity fluctuations by reconstructing the populations via regularized LBM — `f = feq(rho, u+u') + regularized fneq`. Reuses FoilCFD's existing `regularizeFneq` (Latt-Chopard) verbatim; the strip slots into the collision step with no new operator. |
| Klein, M., Sadiki, A., Janicka, J.: *A digital filter based generation of inflow data for spatially developing direct numerical or large eddy simulations.* J. Comput. Phys. 186(2), 652-665 (2003); DOI 10.1016/S0021-9991(03)00090-1. | The **digital-filter method (DFM)** generating the `u'` field fed into the Xue reconstruction: filtered white noise matching a target length/time scale and Reynolds-stress tensor. The lightest per-step generator for an explicit kernel (precomputed coefficients + a small convolution of a seeded random field — reproducible like the speck). |
| Jarrin, N., Benhamadouche, S., Laurence, D., Prosser, R.: *A synthetic-eddy-method for generating inflow conditions for large-eddy simulations.* Int. J. Heat Fluid Flow 27(4), 585-593 (2006); DOI 10.1016/j.ijheatfluidflow.2006.02.006. | Higher-fidelity SEM alternative to the DFM (turbulence as superposed coherent eddies, full Reynolds-stress anisotropy); held in reserve if DFM-tripped transition is too weak. |
| Schmidt, S., Breuer, M.: *Source term based synthetic turbulence inflow generator for eddy-resolving predictions of an airfoil flow including a laminar separation bubble.* Computers & Fluids 146, 1-22 (2017); DOI 10.1016/j.compfluid.2016.12.023. | The conceptual blueprint for a *localized interior* trip strip (not an inflow plane): synthetic turbulence as a volume-force source at an arbitrary location to seed transition upstream of a laminar separation bubble on an airfoil — FoilCFD's exact geometry. |
| Schlatter, P., Örlü, R.: *Turbulent boundary layers at moderate Reynolds numbers: inflow length and tripping effects.* J. Fluid Mech. 710, 5-34 (2012); DOI 10.1017/jfm.2012.324. | The form/placement of the trip (thin near-wall random-volume-force strip at low Re) and the **calibration caveat**: trip strength must be tuned and the resulting BL state (θ, H, Cf) validated, since over/under-tripping shifts the virtual origin. Drives the Phase-3 validation step. |

### Continuous-refinement landscape (evaluated 2026-06-16, decision in the graded-refinement plan)

Evaluated for the owner's continuous-gradient ("limit as Δx → finer") dream. **Verdict:**
the integer factor-of-2 rule is fundamental ONLY to *exact streaming* (populations hop
exactly one cell/step, Δt ∝ Δx). Genuinely continuous / non-integer resolution change is
possible but ONLY by replacing exact streaming with an interpolated gather — which is
architecturally incompatible with FoilCFD's flag-predicated boundary pull (bounce-back,
slip mirroring, q-LIBB) near the surface that produces the Cd/δ99 the mission needs. So
the gradient is realized as a **staircase of stacked factor-2 levels** (Phase 2), with a
**bulk-only** interpolated-gather (ISLBM) reserved for Phase 3 where it is well-posed.
This is lattice-*metric* stretching (grid dx varies; geometry untouched) — distinct from
the geometry-distorting coordinate stretching rejected 2026-06-12.

| Source | Verdict |
|---|---|
| He, X., Luo, L.-S., Dembo, M.: *Some Progress in Lattice Boltzmann Method. Part I. Nonuniform Mesh Grids.* J. Comput. Phys. 129(2), 357-363 (1996); DOI 10.1006/jcph.1996.0255. | The original interpolation-supplemented LBM (ISLBM): keep collision-streaming on a uniform lattice, interpolate onto an arbitrary non-uniform mesh after streaming. Proof of concept that interpolation permits non-integer, smoothly-graded spacing. **Phase-3 basis (bulk only).** |
| Xu, A., Zhao, Z., Xu, B.-R., Jiang, L.-S.: *Interpolation-supplemented lattice Boltzmann simulation of thermal convection on non-uniform meshes.* Int. J. Heat Mass Transfer 255, 127790 (2026); DOI 10.1016/j.ijheatmasstransfer.2025.127790; arXiv:2509.01099. | Modern GPU ISLBM: quadratic-interp streaming on a smoothly-stretched (growth ≤1.0044) Cartesian mesh at **60-70% of uniform MLUPS**, stable, ~3rd order. The realistic cost estimate for a Phase-3 bulk gather on sm_120; non-coalesced access is the dominant penalty. |
| Krämer, A., Küllmer, K., Reith, D., Joppich, W., Foysi, H.: *Semi-Lagrangian off-lattice Boltzmann method for weakly compressible flows.* Phys. Rev. E 95(2), 023305 (2017); DOI 10.1103/PhysRevE.95.023305. | SLLBM: backtrace each velocity's characteristic to an off-node departure point, interpolate. Genuinely continuous + decouples Δt from Δx + arbitrary meshes — but a near-total kernel rewrite with non-exact mass conservation. Rejected as a near-term path; the most powerful long-term option. |
| Shu, C., Niu, X.D., Chew, Y.T.: *Taylor-series expansion and least-squares-based lattice Boltzmann method (TLLBM).* Phys. Rev. E 65(3), 036708 (2002); DOI 10.1103/PhysRevE.65.036708. | Mesh-agnostic Taylor+least-squares update ("no limitation on mesh structure"). A generalized interpolation LBM; heavier machinery than ISLBM for similar payoff. Noted, not adopted. |
| Di Ilio, G., Dorschner, B., Bella, G., Succi, S., Karlin, I.V.: *Simulation of turbulent flows with the entropic multirelaxation time lattice Boltzmann method on body-fitted meshes.* J. Fluid Mech. 849, 35-56 (2018); DOI 10.1017/jfm.2018.413. | Semi-Lagrangian streaming + entropic collision + FE interpolation on body-fitted unstructured meshes (cylinder wake Re=3900). The body-fitted SLLBM variant; same rewrite cost verdict as Krämer 2017. |

VG-placement anchors (Lin 2002; Strausak 2021; Wentz & Seetharam; McGhee &
Beasley TM X-72843) carry over from the tables above and drive the FoilCFD
VG-guidance overlay (Lin: VGs 5-10 h upstream of separation onset, h = 0.1-1.0
delta99; Strausak: x/c ~ 0.07, +/-15 deg counter-rotating pairs, l = 3h).

### Rotor models: actuator disk and actuator line (added 2026-12-01)

References for the headless library's rotor models (`src/lib/rotor_models.cuh`,
`foilcfd_add_actuator_disk` / `foilcfd_add_actuator_line`) and their GPU test
(`tests/test_rotor_models.c`).

| Citation | Use in FoilCFD |
|---|---|
| Kupershtokh, A.L., Medvedev, D.A., Karpov, D.I.: *On equations of state in a lattice Boltzmann method.* Comput. Math. Appl. 58(5), 965-974 (2009); DOI 10.1016/j.camwa.2009.02.024. | The exact difference method (EDM): a body force enters as f_q += feq(rho, u + F/rho) - feq(rho, u), the physical velocity is u + F/(2 rho). Every rotor-model force is added this way, in a separate post-collision kernel on a sparse cell list, so the stream-collide kernel is untouched. |
| Sorensen, J.N., Shen, W.Z.: *Numerical modeling of wind turbine wakes.* J. Fluids Eng. 124(2), 393-399 (2002); DOI 10.1115/1.1471361. | The actuator line: blade forces from sampled velocity and 2-D polars, spread onto the grid with a 3-D Gaussian kernel eta = exp(-(d/eps)^2) / (eps^3 pi^1.5). |
| Troldborg, N.: *Actuator line modeling of wind turbine wakes.* PhD thesis, Technical University of Denmark (2009). | Kernel width of about two cells and the rule that the tip move under one cell per step; the basis of the default epsilon (2 cells) and of the reference speed share 0.3 of the tip speed. |
| Jha, P.K., Churchfield, M.J., Moriarty, P.J., Schmitz, S.: *Guidelines for volume force distributions within actuator line modeling of wind turbines on large-eddy simulation-type grids.* J. Sol. Energy Eng. 136(3), 031003 (2014); DOI 10.1115/1.4026252 (preprint OSTI 1122303). | Grid-based kernel widths (eps / dx near 2) and their effect on tip loading; why epsilon is given in cells and bounded to 1..8. |
| Shen, W.Z., Mikkelsen, R., Sorensen, J.N., Bak, C.: *Tip loss corrections for wind turbine computations.* Wind Energy 8(4), 457-475 (2005); DOI 10.1002/we.153. | The optional tip factor F1 = (2/pi) acos(exp(-g B (R - r) / (2 r sin phi))), g = exp(-0.125 (B Omega R / U - 21)) + 0.1, applied to lift and drag (`tip_correction`). |
| Viterna, L.A., Corrigan, R.D.: *Fixed pitch rotor performance of large horizontal axis wind turbines.* DOE/NASA Workshop on Large Horizontal Axis Wind Turbines, NASA CP-2230 (1982). | The post-stall polar: Cl = A1 sin 2a + A2 cos^2 a / sin a, Cd = B1 sin^2 a + B2 cos a, Cd_max = 1.11 + 0.018 AR, constants set for continuity at stall. |
| Glauert, H.: *Airplane propellers.* In Durand, W.F. (ed.), Aerodynamic Theory, Vol. IV, Div. L. Springer (1935). | Axial momentum theory and blade-element momentum theory with Prandtl's tip loss: the BEMT the actuator-line test computes for comparison. |
| Leishman, J.G.: *Principles of Helicopter Aerodynamics,* 2nd ed. Cambridge University Press (2006). | Momentum theory in hover and climb (v_i = -V/2 + sqrt(V^2/4 + T/(2 rho A))) and the figure of merit T^1.5 / P the disk tests compare; the reference-speed estimate of an actuator disk (the far-wake speed V + 2 v_i). |
| Pereira, J.L.: *Hover and wind-tunnel testing of shrouded rotors for improved micro air vehicle design.* PhD thesis, University of Maryland (2008). | Ideal shrouded-rotor momentum theory: at equal power a shroud with exit-to-disk area ratio sigma gives (2 sigma)^(1/3) the open rotor's thrust, and the rotor carries 1/(2 sigma) of the total; the band of the ducted-disk test. |

### Moving bodies: prescribed rigid motion (added 2026-12-09)

References for the headless library's moving bodies (`foilcfd_set_body_motion`,
`src/lib/foilcfd_capi.cpp` and `src/lib/body_kernels.cu`; design in
[docs/MOVING_BODIES.md](MOVING_BODIES.md)) and their validations
(`tests/test_moving_bodies.cpp`).

| Citation | Use in FoilCFD |
|---|---|
| Ladd, A.J.C.: *Numerical simulations of particulate suspensions via a discretized Boltzmann equation. Part 1. Theoretical foundation.* J. Fluid Mech. 271, 285-309 (1994); DOI 10.1017/S0022112094001771. | The moving-wall bounce-back term 6 w_q rho_w (c_q . u_w) every link of a moving body carries (already the rotors' and the ground's). |
| Wen, B., Zhang, C., Tu, Y., Wang, C., Fang, H.: *Galilean invariant fluid-solid interfacial dynamics in lattice Boltzmann simulations.* J. Comput. Phys. 266, 161-170 (2014); DOI 10.1016/j.jcp.2014.02.018. | The Galilean-invariant momentum exchange the loads of a moving body are measured with. |
| Caiazzo, A.: *Analysis of lattice Boltzmann nodes initialisation in moving boundary problems.* Prog. Comput. Fluid Dyn. 8(1-4), 3-10 (2008); DOI 10.1504/PCFD.2008.018074. | The refill of the cells a scheduled body uncovers: the equilibrium at the boundary velocity plus a neighbour's non-equilibrium part (eq. 26), which the paper shows restores the interior scheme's accuracy where the equilibrium refill alone leaves a first-order error. |
| Lallemand, P., Luo, L.-S.: *Lattice Boltzmann method for moving boundaries.* J. Comput. Phys. 184(2), 406-421 (2003); DOI 10.1016/S0021-9991(02)00022-0. | The boundary velocity the refilled node's equilibrium takes (the "simple approach" Caiazzo starts from). |
| Aidun, C.K., Lu, Y., Ding, E.-J.: *Direct analysis of particulate suspensions with inertia using the discrete Boltzmann equation.* J. Fluid Mech. 373, 287-311 (1998); DOI 10.1017/S0022112098002493. | The momentum of covered and uncovered nodes, which the library's loads leave out (stated as a limit: spikes at the re-cut period). |
| Bouzidi, M., Firdaouss, M., Lallemand, P.: *Momentum transfer of a Boltzmann-lattice fluid with boundaries.* Phys. Fluids 13(11), 3452-3459 (2001); DOI 10.1063/1.1399290. | Interpolated bounce-back, considered for moving bodies and left to the app's resolved vanes (docs/MOVING_BODIES.md, "What was not chosen"). |
| Theodorsen, T.: *General theory of aerodynamic instability and the mechanism of flutter.* NACA Report 496 (1935); NTRS 19930090935. | The lift of a thin airfoil plunging or pitching harmonically, C(k) = H1(k) / (H1(k) + i H0(k)): the amplitude and phase the small-amplitude validations are checked against. |
| McAlister, K.W., Carr, L.W., McCroskey, W.J.: *Dynamic stall experiments on the NACA 0012 airfoil.* NASA TP-1100 (1978); NTRS 19780009057. | The dynamic stall validation: alpha = 15 + 10 sin wt, k = 0.10, Re 2.5e6, M 0.09. Table 2, case 54(d) (no modification, no end plates): Cl max 2.74, Cd max 1.11, -Cm max 0.46, mean Cl 1.18. Table 3 (end plates): Cn max at wt = 1.16 rad, -Cm max at 1.26 rad. Fig. 6: static Cn peaks near 1.5 at about 16 deg; the authors put the tunnel's wall interference at up to 15 % of the normal force (chord-to-width 0.4). |
| Abbott, I.H., von Doenhoff, A.E.: *Theory of Wing Sections.* Dover (1959). | The NACA 4-digit thickness distribution of the validations' NACA 0012 (with the closed-edge last coefficient -0.1036), and thin-airfoil theory's lift slope of 2 pi per radian the polar check is held to. |

## House findings worth citing internally

- Quasi-2D span-periodic LBM domains never reach a stall break (lift keeps
  rising past 20 deg via coherent spanwise rollers); a single mid-span bump
  ("speck") breaks the artificial coherence — see suite reports under
  `gpu/fluidx3d/results/suite/`.
- FluidX3D's voxelizer parity-counts along the minimum-cross-section axis;
  thin plates along that axis can vanish wholesale. Solids smaller than one
  lattice cell in any dimension must be stamped analytically (see the
  stamper in `gpu/fluidx3d/setup_glasair.cpp`) with a one-cell floor.
