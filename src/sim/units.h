// Physical <-> lattice unit conversion. This header is the ONLY place in the
// codebase where dx/dt/viscosity scaling, the tau stability clamp, and the
// effective-vs-target Reynolds number computation live (plan section 4.3).
// Every other module asks this header; nobody re-derives scaling locally.
// FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
#pragma once

#include <algorithm>
#include <cmath>

namespace foilcfd {

// ---------------------------------------------------------------------------
// Hard solver-stability constants. These are physics-of-the-method limits,
// not tunables; changing them changes what "stable" means everywhere.
// ---------------------------------------------------------------------------

/// Default lattice Mach proxy: inlet speed in lattice units. 0.08 keeps the
/// compressibility error of the LBM equilibrium (O(Ma^2)) under ~1%.
inline constexpr float kDefaultULat = 0.08f;

/// Absolute ceiling on u_lat. Above ~0.12 the D3Q19 equilibrium expansion
/// breaks down and TRT goes unstable regardless of viscosity.
inline constexpr float kMaxULat = 0.12f;

/// Minimum permitted relaxation time. tau -> 0.5 is the zero-viscosity limit;
/// 0.5005 leaves just enough physical viscosity that the Smagorinsky eddy
/// term can carry the rest of the stabilization (plan section 4.3).
inline constexpr float kMinTau = 0.5005f;

/// Kinematic viscosity of air at ~15 C [m^2/s]; the UI default.
inline constexpr float kNuAir = 1.48e-5f;

/// TRT "magic parameter" Lambda = 3/16: best wall location accuracy with
/// half-way bounce-back (plan section 4.1). Lives here because it is part of
/// the unit/relaxation contract shared by solver and tests.
inline constexpr float kTRTMagicLambda = 3.0f / 16.0f;

/// Smagorinsky constant for the LES subgrid model (plan section 4.1).
/// 0.1733 is the Smagorinsky-Lilly derivation C = (1/pi)*(2/(3*C_K))^(3/4)
/// with Kolmogorov constant C_K = 3/2 — the value proven out by GPU-LBM aero
/// runs at effectively unbounded Reynolds number. The previous 0.12 gave
/// less than HALF the eddy damping (the prefactor goes with Cs^2) and let
/// separated shear layers at high AoA run away at the tau stability clamp
/// (deep-stall divergence around 2 flow-throughs).
inline constexpr float kSmagorinskyCs = 0.1733f;

// ---------------------------------------------------------------------------
// User-facing physical inputs.
// ---------------------------------------------------------------------------

/// @brief What the user specifies: a real wing section in real air.
struct PhysicalParams {
    float chord_m     = 1.2f;    ///< Chord length [m].
    float airspeed_ms = 30.0f;   ///< Freestream airspeed [m/s].
    float nu_m2s      = kNuAir;  ///< Kinematic viscosity [m^2/s].
};

// ---------------------------------------------------------------------------
// Resolution presets and the High Fidelity mode bundle.
// ---------------------------------------------------------------------------

/// @brief Chord-resolution presets exposed in the UI (plan section 9.2).
/// Grid dimensions scale proportionally with chord cells so the domain keeps
/// the same physical extent. The in-plane box size is set by the user's domain
/// margins (UIParams::domain, consumed by defaultLayout); the spanwise extent
/// stays at the original 0.375*N_c proportion.
enum class ResolutionPreset {
    Fast,     ///< 192 cells/chord — interactive exploration.
    Default,  ///< 256 cells/chord — the standard grid (768 x 320 x 96).
    Fine,     ///< 320 cells/chord — High Fidelity entry level.
    Ultra,    ///< 384 cells/chord — High Fidelity, large VRAM only.
};

/// @brief Cells per chord for a given preset.
constexpr int chordCellsFor(ResolutionPreset p) {
    switch (p) {
        case ResolutionPreset::Fast:    return 192;
        case ResolutionPreset::Default: return 256;
        case ResolutionPreset::Fine:    return 320;
        case ResolutionPreset::Ultra:   return 384;
    }
    return 256;
}

/// @brief Settings bundle applied when the user toggles High Fidelity mode
/// (Mission statement: engineering-useful deltas for VG placement decisions).
///
/// High Fidelity trades interactivity for accuracy: finer grid, lower lattice
/// Mach (less compressibility error), force averaging over many flow-throughs,
/// and the dual-resolution Richardson trend readout with an error bar on
/// Cl/Cd deltas.
struct HighFidelityPreset {
    bool             enabled            = false;
    ResolutionPreset resolution         = ResolutionPreset::Fine;
    float            u_lat              = 0.05f; ///< Lowered from 0.08 — halves Ma^2 error.
    float            forceEmaFlowThroughs = 8.0f;  ///< EMA window in flow-through times.
    bool             richardsonReadout  = true;  ///< Run Fast-grid companion, extrapolate
                                                 ///< Cl/Cd trend, display an error bar.
};

/// @brief The standard (non-HiFi) defaults, for symmetry with the above.
struct StandardPreset {
    ResolutionPreset resolution           = ResolutionPreset::Default;
    float            u_lat                = kDefaultULat;
    float            forceEmaFlowThroughs = 1.0f;  ///< ~one flow-through (plan 4.4).
};

// ---------------------------------------------------------------------------
// The derived lattice scaling — the single conversion authority.
// ---------------------------------------------------------------------------

/// @brief Everything derived from (PhysicalParams, N_c, u_lat). Construct via
/// computeScaling(); never fill by hand, so the clamp logic cannot be bypassed.
struct LatticeScaling {
    // --- inputs echoed back (so a scaling object is self-describing) ---
    PhysicalParams phys;          ///< The physical inputs this scaling was built from.
    int   chordCells = 256;      ///< N_c: chord length in lattice cells.
    float u_lat      = kDefaultULat; ///< Inlet speed in lattice units (clamped to kMaxULat).

    // --- derived conversion factors ---
    float dx = 0.0f;             ///< Cell size [m] = chord_m / N_c.
    float dt = 0.0f;             ///< Time step [s] = u_lat * dx / airspeed_ms.

    // --- derived lattice-side quantities ---
    float nu_lat_target = 0.0f;  ///< Viscosity in lattice units the physics asks for.
    float nu_lat        = 0.0f;  ///< Viscosity actually used (after the tau clamp).
    float tau           = 0.0f;  ///< Relaxation time = 3*nu_lat + 0.5, clamped >= kMinTau.
    bool  tauClamped    = false; ///< True when the target Re was unreachable.

    // --- the honesty numbers (plan: DISPLAY BOTH in the UI) ---
    float reTarget    = 0.0f;    ///< Re the user asked for: U*c/nu_phys (often ~2.5e6).
    float reEffective = 0.0f;    ///< Re actually simulated: u_lat*N_c/nu_lat.

    // ------ conversion helpers (lattice <-> physical) ------

    /// @brief Convert a physical velocity [m/s] to lattice units.
    float velocityToLattice(float v_ms) const { return v_ms * dt / dx; }

    /// @brief Convert a lattice velocity to physical units [m/s].
    float velocityToPhysical(float v_lat) const { return v_lat * dx / dt; }

    /// @brief Convert a physical time span [s] to a (fractional) step count.
    float timeToSteps(float seconds) const { return seconds / dt; }

    /// @brief Convert a step count to physical seconds.
    float stepsToTime(float steps) const { return steps * dt; }

    /// @brief Convert a physical length [m] to lattice cells.
    float lengthToLattice(float meters) const { return meters / dx; }

    /// @brief Convert lattice cells to physical meters.
    float lengthToPhysical(float cells) const { return cells * dx; }

    /// @brief One flow-through time expressed in lattice steps: the time for
    /// the freestream to cross the full domain length nx (used to size the
    /// force EMA window and the convergence gate).
    float flowThroughSteps(int nx) const {
        return static_cast<float>(nx) / std::max(u_lat, 1e-6f);
    }

    /// @brief Lift/drag force coefficient normalization. Momentum-exchange
    /// forces come out in lattice units; the reference dynamic pressure is
    /// 0.5 * rho_lat * u_lat^2 over the projected area (chord x span), with
    /// rho_lat = 1 by LBM convention. C = F_lat / (0.5 * u_lat^2 * N_c * nz).
    /// @param forceLat Lattice-unit force component (x for drag, y for lift).
    /// @param spanCells Spanwise extent nz of the domain in cells.
    float forceToCoefficient(float forceLat, int spanCells) const {
        const float qref = 0.5f * u_lat * u_lat
                         * static_cast<float>(chordCells)
                         * static_cast<float>(spanCells);
        return (qref > 0.0f) ? forceLat / qref : 0.0f;
    }

    // ------ dimensional conversions for the headless library ------
    //
    // The lattice carries rho_lat = 1 for the reference fluid, so a lattice
    // momentum per step maps to a physical force through the reference
    // density and the (dx, dt) pair:
    //   F_phys = F_lat * rho_phys * dx^4 / dt^2        [N]
    //   M_phys = M_lat * rho_phys * dx^5 / dt^2        [N m]   (arm in cells)
    //   p_phys = cs^2 (rho_lat - 1) * rho_phys (dx/dt)^2  [Pa, gauge]
    // Computed in double: dx^4 is ~1e-12 for millimetre cells, and a float
    // product of four such factors loses digits the caller will want.

    /// @brief Lattice force (momentum per step) to Newtons.
    /// @param forceLat Momentum-exchange force in lattice units.
    /// @param rhoPhys  Reference fluid density [kg/m^3].
    double forceToPhysical(double forceLat, double rhoPhys) const {
        if (dt <= 0.0f) return 0.0;
        const double d = static_cast<double>(dx);
        const double t = static_cast<double>(dt);
        return forceLat * rhoPhys * (d * d * d * d) / (t * t);
    }

    /// @brief Lattice moment (cells x lattice force) to Newton-metres.
    /// @param momentLat Moment in lattice units (arm measured in cells).
    /// @param rhoPhys   Reference fluid density [kg/m^3].
    double momentToPhysical(double momentLat, double rhoPhys) const {
        return forceToPhysical(momentLat, rhoPhys) * static_cast<double>(dx);
    }

    /// @brief Lattice density to gauge pressure [Pa] about the reference
    /// state, through the ideal-gas-like LBM equation of state p = cs^2 rho
    /// with cs^2 = 1/3 (D3Q19).
    /// @param rhoLat  Local lattice density.
    /// @param rhoPhys Reference fluid density [kg/m^3].
    double pressureToPhysical(double rhoLat, double rhoPhys) const {
        if (dt <= 0.0f) return 0.0;
        const double c = static_cast<double>(dx) / static_cast<double>(dt);
        return (rhoLat - 1.0) / 3.0 * rhoPhys * c * c;
    }

    /// @brief Physical angular velocity [rad/s] to lattice units [rad/step].
    double angularVelocityToLattice(double omegaRadS) const {
        return omegaRadS * static_cast<double>(dt);
    }
};

/// @brief Build the full lattice scaling from physical inputs (the ONLY
/// sanctioned constructor for LatticeScaling).
///
/// Derivation (plan section 4.3):
///   dx = c_phys / N_c
///   dt = u_lat * dx / U_phys              (fixes the velocity scale)
///   nu_lat = nu_phys * dt / dx^2          (diffusive scaling of viscosity)
///   tau    = 3 * nu_lat + 0.5             (BGK/TRT relation, cs^2 = 1/3)
/// If tau falls below kMinTau the target Reynolds number is unreachable at
/// this resolution: we clamp tau, recompute the achievable nu_lat, and report
/// the *effective* Re alongside the target so the UI can show both numbers.
///
/// @param phys       Physical chord/airspeed/viscosity.
/// @param chordCells Chord resolution N_c (cells per chord).
/// @param u_lat      Desired lattice inlet speed; clamped to kMaxULat.
/// @return Fully-populated, internally-consistent LatticeScaling.
inline LatticeScaling computeScaling(const PhysicalParams& phys,
                                     int chordCells,
                                     float u_lat = kDefaultULat) {
    LatticeScaling s;
    s.phys       = phys;
    s.chordCells = chordCells;
    s.u_lat      = std::min(u_lat, kMaxULat);

    // Length and time scales follow directly from chord resolution + velocity scale.
    s.dx = phys.chord_m / static_cast<float>(chordCells);
    s.dt = s.u_lat * s.dx / phys.airspeed_ms;

    // Viscosity converts with the diffusive factor dt/dx^2.
    s.nu_lat_target = phys.nu_m2s * s.dt / (s.dx * s.dx);

    // tau = 3*nu + 1/2 in lattice units (cs^2 = 1/3). Clamp for stability:
    // below kMinTau the scheme is unusable, so we accept a higher viscosity
    // (= lower effective Re) and tell the user the truth about it.
    const float tauTarget = 3.0f * s.nu_lat_target + 0.5f;
    s.tau        = std::max(tauTarget, kMinTau);
    s.tauClamped = (tauTarget < kMinTau);
    s.nu_lat     = (s.tau - 0.5f) / 3.0f;

    // Both Reynolds numbers, for the "simulating at Re X (target Y)" readout.
    s.reTarget    = phys.airspeed_ms * phys.chord_m / phys.nu_m2s;
    s.reEffective = s.u_lat * static_cast<float>(chordCells) / s.nu_lat;
    return s;
}

/// @brief Build the lattice scaling from a CELL SIZE and a reference speed
/// (the headless library path, foilcfd.h). The airfoil app fixes dx from a
/// chord and the cell count; a general body in a box instead names dx
/// directly, and its fastest characteristic speed need not be the inflow: a
/// propeller tip, a moving ground or a hovering rotor in still air (zero
/// inflow) all set the Mach budget. So the time step is pinned by the
/// REFERENCE speed, and the inlet's lattice speed follows from it:
///   dt     = uLatRef * dx / U_ref           (U_ref -> uLatRef, the Mach cap)
///   u_lat  = U_inflow * dt / dx             (<= uLatRef by construction)
///   nu_lat = nu_phys * dt / dx^2,  tau = 3 nu_lat + 1/2, clamped as above.
/// The reference LENGTH (refLengthCells) only feeds the two Reynolds-number
/// readouts and the chord-normalized helpers; pick the body's own size.
/// With U_inflow = 0 the inlet holds still air and reTarget reports the
/// Reynolds number at U_ref instead (the only meaningful speed left).
/// @param dxMeters       Cell size [m] (> 0).
/// @param inflowMs       Inflow speed magnitude [m/s] (>= 0).
/// @param refSpeedMs     Fastest characteristic speed [m/s]; raised to at
///                       least inflowMs so the inlet never exceeds uLatRef.
/// @param nuM2s          Kinematic viscosity [m^2/s].
/// @param refLengthCells Reference length in cells (Reynolds readouts).
/// @param uLatRef        Lattice speed assigned to U_ref; clamped to kMaxULat.
/// @return Fully-populated LatticeScaling (dt = 0 when the inputs are
///         unusable: dx <= 0 or no speed at all — callers must refuse it).
inline LatticeScaling computeScalingFromCellSize(float dxMeters, float inflowMs,
                                                 float refSpeedMs, float nuM2s,
                                                 int refLengthCells,
                                                 float uLatRef = kDefaultULat) {
    LatticeScaling s;
    // Defensive floor on every input: a zero or negative value would make dt
    // and nu infinite or negative, and those propagate silently into tau.
    const float inflow = std::max(inflowMs, 0.0f);
    const float uRef   = std::max(refSpeedMs, inflow);
    const float ulRef  = std::clamp(uLatRef, 1e-4f, kMaxULat);
    const int   nRef   = std::max(refLengthCells, 1);
    s.phys.chord_m     = dxMeters * static_cast<float>(nRef);
    s.phys.airspeed_ms = inflow;
    s.phys.nu_m2s      = nuM2s;
    s.chordCells       = nRef;
    s.dx               = dxMeters;
    if (!(dxMeters > 0.0f) || !(uRef > 0.0f) || !(nuM2s > 0.0f)) {
        s.dt = 0.0f; // the caller's refusal signal
        return s;
    }

    // Time step from the reference speed; the inlet speed follows.
    s.dt    = ulRef * dxMeters / uRef;
    s.u_lat = inflow * s.dt / dxMeters;

    // Viscosity and the tau clamp, exactly as computeScaling does it.
    s.nu_lat_target = nuM2s * s.dt / (dxMeters * dxMeters);
    const float tauTarget = 3.0f * s.nu_lat_target + 0.5f;
    s.tau        = std::max(tauTarget, kMinTau);
    s.tauClamped = (tauTarget < kMinTau);
    s.nu_lat     = (s.tau - 0.5f) / 3.0f;

    // Reynolds readouts over the reference length, at the reference speed
    // (the inflow may be zero for a hovering rotor).
    s.reTarget    = uRef * s.phys.chord_m / nuM2s;
    s.reEffective = ulRef * static_cast<float>(nRef) / s.nu_lat;
    return s;
}

/// @brief The maximum Reynolds number achievable at a given resolution and
/// lattice speed, i.e. with tau pinned at the clamp. Useful for the UI to
/// show "what resolution would I need" guidance without building a scaling.
inline float maxEffectiveRe(int chordCells, float u_lat = kDefaultULat) {
    const float nuMin = (kMinTau - 0.5f) / 3.0f;
    return std::min(u_lat, kMaxULat) * static_cast<float>(chordCells) / nuMin;
}

/// @brief Lattice scaling of a refined level derived from its parent
/// (plan M-refine, acoustic scaling): dx and dt shrink by the factor, u_lat
/// is unchanged, and the lattice viscosity GROWS by the factor so the
/// physical viscosity matches across levels:
///   nu_phys = nu_lat * dx^2/dt  ->  nu_lat_f = m * nu_lat_c.
/// Consequently tau_f = 3*m*nu_lat_c + 1/2 = m*(tau_c - 1/2) + 1/2, which is
/// FARTHER from the stability floor than the parent — a coupled fine level
/// can never be the stability bottleneck. Both Reynolds numbers are shared
/// across levels (Re_eff = u_lat * m*N_c / (m*nu_lat) is invariant): the
/// refined level buys spatial resolution at the same Re, not a higher Re.
/// @param parent The coarse level's scaling (from computeScaling()).
/// @param factor Refinement factor m (2 for the v1 patch).
/// @return Fully-populated fine-level scaling.
inline LatticeScaling refinedScaling(const LatticeScaling& parent, int factor) {
    LatticeScaling f = parent;
    const float m = static_cast<float>(factor);
    f.chordCells    = parent.chordCells * factor;
    f.dx            = parent.dx / m;
    f.dt            = parent.dt / m;
    f.nu_lat_target = parent.nu_lat_target * m;
    f.nu_lat        = parent.nu_lat * m;
    f.tau           = 3.0f * f.nu_lat + 0.5f;
    // reTarget/reEffective are level-invariant; tauClamped describes the
    // PARENT's clamp state (the fine tau is derived, never clamped itself).
    return f;
}

// ---------------------------------------------------------------------------
// Startup viscosity ramp (plan section 4.3): fresh runs start at 4x the target
// viscosity and ramp linearly to target over the first 2*nx steps, killing the
// impulsive-start pressure shock that otherwise rings through the domain.
// ---------------------------------------------------------------------------

/// @brief Viscosity multiplier at the start of the ramp.
inline constexpr float kStartupNuMultiplier = 4.0f;

/// @brief Ramp length in units of nx (domain lengths of steps).
inline constexpr int kStartupRampNxFactor = 2;

// ---------------------------------------------------------------------------
// Pre-steps warmup (2026-06-20): BEFORE the wind is introduced, run a short
// phase with the inlet held at REST (u = 0) and a deliberately ENORMOUS
// viscosity, so any startup transient injected by a freshly-voxelized sharp
// solid (a thin VG vane is a near step-discontinuity in an almost-inviscid
// lattice) is dissipated while there is literally no flow to convert it into a
// propagating acoustic pulse. The air physically takes time to reach the
// geometry from the inlet anyway, so this phase corrupts no real physics — it
// only damps the from-rest shockwave the VGs were emitting. After the pre-steps
// the normal velocity + viscosity ramps run, so the wind arrives gently against
// an already-calm field. kPreStepTau is an ABSOLUTE comfortable relaxation time
// (NOT a multiple of the near-floor target nu, which would still be ~inviscid).
// ---------------------------------------------------------------------------

/// @brief Number of zero-wind super-viscous pre-steps before the wind ramp.
/// Sized so even a deep VG cascade settles; the UI surfaces progress as
/// "Pre-Steps N/M". 0 disables the phase.
inline constexpr long long kPreSteps = 100;

/// @brief Absolute relaxation time during the pre-steps (very viscous: ~0.8x
/// the lattice sound-crossing damping). Far above kMinTau so the lattice is
/// genuinely diffusive regardless of how clamped the run's steady tau is.
inline constexpr float kPreStepTau = 0.9f;

/// @brief Effective relaxation time during the startup ramp.
/// @param scaling   The run's lattice scaling (provides the target tau).
/// @param step      Current step index since the fresh start (0-based).
/// @param nx        Domain length in cells; ramp lasts kStartupRampNxFactor * nx steps.
/// @return tau to use this step: starts at the 4x-viscosity tau, linearly
///         relaxes to scaling.tau, then stays there.
inline float rampedTau(const LatticeScaling& scaling, long long step, int nx) {
    const long long rampSteps =
        static_cast<long long>(kStartupRampNxFactor) * static_cast<long long>(nx);
    if (step >= rampSteps) return scaling.tau;
    // Interpolate in viscosity space (linear nu ramp), then convert to tau —
    // ramping tau directly would make the nu ramp slightly non-linear.
    const float t      = static_cast<float>(step) / static_cast<float>(rampSteps);
    const float nuNow  = scaling.nu_lat * (kStartupNuMultiplier + t * (1.0f - kStartupNuMultiplier));
    return 3.0f * nuNow + 0.5f;
}

// ---------------------------------------------------------------------------
// Startup INLET-VELOCITY ramp: a fresh field is initialized AT REST (u=0), and
// the inlet velocity eases from 0 up to the target u_lat over the startup
// window. Slamming the full freestream in at t=0 leaves the fluid moving past a
// stationary solid with a flat (uniform) pressure field — not a valid flow
// state — so the first collisions emit a violent pressure correction that rings
// off the leading/trailing edges as an acoustic shock (the "shockwave from the
// foil" on every reset/init). Accelerating from rest lets the stagnation /
// suction pressure field develop smoothly around the body, no shock to radiate.
// ---------------------------------------------------------------------------

/// @brief Fraction of the startup ramp window over which the inlet velocity
/// eases in. Kept shorter than the full viscosity ramp so the flow reaches
/// speed (and the force gate's flow-through clock becomes meaningful) well
/// before the viscosity has finished relaxing.
inline constexpr float kVelocityRampFraction = 0.5f;

/// @brief Inlet/freestream lattice velocity to drive this step (0-based step
/// since the fresh start). Smoothstep ease from 0 to scaling.u_lat over
/// kVelocityRampFraction of the viscosity-ramp window, then constant. The
/// smoothstep (zero initial slope) avoids even the gentle kink a linear ramp
/// would leave at t=0.
/// @param scaling The run's lattice scaling (provides target u_lat).
/// @param step    Steps since the fresh start.
/// @param nx      Domain length in cells (sets the ramp window with the factors).
inline float rampedU(const LatticeScaling& scaling, long long step, int nx) {
    const long long rampSteps = static_cast<long long>(
        kVelocityRampFraction * static_cast<float>(kStartupRampNxFactor)
            * static_cast<float>(nx));
    if (rampSteps <= 0 || step >= rampSteps) return scaling.u_lat;
    const float t = static_cast<float>(step) / static_cast<float>(rampSteps);
    const float s = t * t * (3.0f - 2.0f * t); // smoothstep: 0->1, flat ends
    return scaling.u_lat * s;
}

} // namespace foilcfd
