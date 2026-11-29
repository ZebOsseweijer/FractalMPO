using LinearAlgebra, ITensors, ITensorMPS
using Revise
using Plots
using CUDA
using NDTensors
using Adapt

using FractalMPO
using ProgressMeter
includet("checks.jl")
includet("plots.jl")


# (warmup_kpm()) && (warmup_kpm_gpu())

g     = 3
T, c  = Float32, 1e-8
sites = siteinds("Qudit", g; dim=3)


H_mpo = sierpinski_gasket_flux_mpo(sites, pi/6)

# ============================================================
# Visualize the lattice (sites + hoppings, colored by phase)
# ============================================================


# ============================================================
# Plot all eigenstates
# ============================================================

eig = eigen(Hermitian(Hdense))
energies = eig.values
states   = eig.vectors

# Coordinates of the Sierpiński sites
poss, words = positions(g, 3)

@assert size(poss, 1) == length(energies)
@assert size(states, 1) == size(poss, 1)

outdir = resultsdir("sierpinski_kagome", "eigenstates_g=$g")
mkpath(outdir)

@showprogress for n in eachindex(energies)
    ψ = states[:, n]
    amp = abs2.(ψ)
    amp ./= maximum(amp) 

    # ---------------------------
    # Left: eigenstate on lattice
    # ---------------------------
    p_state = plot_hamiltonian(
        real.(Hdense),
        g;
        d = 3,
        cutoff = 1e-10,
        ms = 0,
        lw = 0.5,
        arrows = false
    )

    plot!(
        p_state;
        axis   = false,
        ticks  = false,
        xlabel = "",
        ylabel = "",
        title  = "Eigenstate $n    E = $(round(energies[n], digits=5))",
    )

    scatter!(
        p_state,
        poss[:, 1],
        poss[:, 2];
        marker_z          = amp,
        markersize        = 7,
        markerstrokewidth = 0,
        clims             = (0,1),
        colorbar          = true,
        colorbar_title    = "|ψ|²",
        label             = false,
    )

    # Draw the lattice bonds underneath the wavefunction
    #
    # If checkLattice/plot_hamiltonian already gives you the lattice edges,
    # see the alternative below for reusing that directly.

    # ---------------------------
    # Right: full spectrum
    # ---------------------------
    
    xspec = collect(1:length(energies))

    p_spec = scatter(
        xspec,
        energies;
        markersize      = 3,
        markerstrokewidth = 0,
        label           = false,
        xlims          = (0, length(energies) + 1),
        xticks          = false,
        ylabel          = "Energy",
        title           = "Spectrum",
    )

    # Highlight current eigenstate
    scatter!(
        p_spec,
        [n],
        [energies[n]];
        markersize = 9,
        marker     = :circle,
        label      = false,
    )
    # ---------------------------
    # Combined figure
    # ---------------------------
    p7 = plot(
        p_state,
        p_spec;
        layout = @layout([a{0.82w} b]),
        size   = (1200, 700),
        margin = 5Plots.mm,
    )

    savefig(
        p7,
        joinpath(outdir, "eigenstate_$(lpad(n, 4, '0')).png")
    )
end