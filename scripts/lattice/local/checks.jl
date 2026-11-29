using ITensors, ITensorMPS, LinearAlgebra
using CUDA
using Test

using FractalMPO
using FractalMPO: _filled_triangle_shift_mpo, _triangle_directional_shifts, _haldane_hop_base4_mpo, _semenoff_mass_base4_mpo
using JLD2, ProgressMeter
include("plots.jl")

function warmup_kpm_gpu(; cutoff=1e-6)
    sites = siteinds("Qudit", 2; dim=4)
    Htest = H_sier_pot_mpo(sites, 2; t=1)
    KPM_tn_gpu(sites, Htest; Nmom=3, xmax=1000, cutoff=cutoff, verbose=false)

    return true
end

function warmup_kpm(; cutoff=1e-8)
    sites = siteinds("Qudit", 2; dim=4)
    Htest = H_sier_pot_mpo(sites, 2; t=1)
    KPM_tn(sites, Htest; Nmom=3, xmax=1000, cutoff=cutoff, verbose=false)

    return true
end

function checkLattice(sites, H::MPO; cutoff=1e-10, lw=1, arrows=true)
    g = length(sites)
    print(bonddims(H))
    d = dim.(siteind(H, 1))

    Hdense = mpo_dense(sites, H)
    N = size(Hdense, 1)
    p1 = heatmap(
        0:N-1,
        0:N-1,
        real.(Hdense),
        yflip=true,
        aspect_ratio=:equal,
        color = :brg, # cgrad([:white, :black]),
        axis = false,
        grid = false,
    )

    p2 = plot_hamiltonian(Hdense, g; d=d, cutoff=cutoff, lw=lw, arrows=arrows)

    return p1, p2
    
end

function compareKPM(sites, H::MPO; Emin=-10, Emax=10, nE=100, Nmom=70, T=Float64, cutoff=1e-10, l1=-1, l2=0.1, )
    d = dim.(siteind(H, 1))
    g = length(H)
    
    H_dense = mpo_dense(sites, H)
    _, LDOS_ex_green    = ldos_greensfunction(H_dense; Nmom=Nmom, nE=nE, Emin=Emin, Emax=Emax)
    _, ρ_dense, _       = ldos_kpm_dense(H_dense; Nmom=Nmom, nE=nE, Emin=Emin, Emax=Emax)
    energies, ρ, _, _   = ldos_kpm_tn(sites, H; Emin=Emin, Emax=Emax, Nmom=Nmom, nE=nE, 
                                    xmax=900000, cutoff=cutoff, trunc1=true, 
                                    trunc2=true, T=T)

    # Total DOS as a function of energy
    dos = vec(sum(ρ; dims=1))

    # Geometry does not change with energy, so calculate it once
    pos, _ = positions(g, d)
    x, y   = pos[:, 1], pos[:, 2]

    output_dir = resultsdir(
        "sierpinski_kagome",
        "g=$(g)_l1=$(l1)_l2=$(l2)_test",
    )
    mkpath(output_dir)

    dos_threshold = 0.005 * maximum(dos)
    significant_indices = findall(>=(dos_threshold), real(dos))

    @showprogress for iE in significant_indices
        Eactual = energies[iE]
        ldos_green_E = @view LDOS_ex_green[:, iE]
        ldos_dense_E = @view ρ_dense[:, iE]
        ldos_mpo_E   = @view ρ[:, iE]

        p_ldos_exac = scatter(
            x,
            y;
            marker_z=ldos_green_E,
            markersize=2,
            markerstrokewidth=0,
            color=:plasma,
            colorbar_title="LDOS",
            aspect_ratio=:equal,
            axis=false,
            grid=false,
            legend=false,
            colorbar=true,
            background_color=:black,
            title="Greens function",
        )

        p_ldos_exac_kpm = scatter(
            x,
            y;
            marker_z=ldos_dense_E,
            markersize=2,
            markerstrokewidth=0,
            color=:plasma,
            colorbar_title="LDOS",
            aspect_ratio=:equal,
            axis=false,
            grid=false,
            legend=false,
            colorbar=true,
            background_color=:black,
            title="Exact KPM",
        )

        p_ldos = scatter(
            x,
            y;
            marker_z=ldos_mpo_E,
            markersize=2,
            markerstrokewidth=0,
            color=:plasma,
            colorbar_title="LDOS",
            aspect_ratio=:equal,
            axis=false,
            grid=false,
            legend=false,
            colorbar=true,
            background_color=:black,
            title="MPO KPM",
        )

        p_dos = plot(
            real.(dos),
            real.(energies);
            ylabel="Energy",
            linewidth=2,
            legend=false,
            grid=false,
            ylims=(Emin, Emax),
            title="DOS",
            # xticks = false
        )

        hline!(
            p_dos,
            [real.(Eactual)];
            linewidth=2,
            linestyle=:dash,
            label=false,
        )

        scatter!(
            p_dos,
            [real.(dos[iE])],
            [real.(Eactual)];
            markersize=5,
            markerstrokewidth=0,
            label=false,
        )

        p_combined = plot(
            p_ldos_exac,
            p_ldos_exac_kpm,
            p_ldos,
            p_dos,
            layout=grid(1, 4, widths=[0.3, 0.3, 0.3, 0.1]),
            size=(1700, 700),
            margin=5Plots.mm,
        )

        energy_string = rpad(round(Eactual, digits=3), 6, '0')

        savefig(
            p_combined,
            joinpath(
                output_dir,
                "CornerStatesSierpinski_E=$(energy_string).pdf",
            ),
        )
    end
end


function offdiagonal_support(H::AbstractMatrix; cutoff=1e-10)
    support = abs.(H) .> cutoff

    for i in axes(H, 1)
        support[i, i] = false
    end

    return support
end


function matrix_connections(H::AbstractMatrix; cutoff=1e-8)
    connections = Tuple{Int,Int}[]

    for j in axes(H, 2)
        for i in axes(H, 1)
            i == j && continue

            if abs(H[i, j]) > cutoff
                push!(connections, (i, j))
            end
        end
    end

    return connections
end

function test_original_is_subset(A, B, cutoff=1e-8)
    support_original = offdiagonal_support(A; cutoff=cutoff)
    support_all      = offdiagonal_support(B; cutoff=cutoff)

    missing_from_all = support_original .& .!support_all

    @test count(missing_from_all) == 0

    println("Original directed connections: ", count(support_original))
    println("All-path directed connections: ", count(support_all))
    println(
        "Original connections absent from all-path MPO: ",
        count(missing_from_all),
    )

    return A, B
end

function extra_two_step_connections(A, B; cutoff=1e-8)
    support_original = offdiagonal_support(A; cutoff=cutoff)
    support_all      = offdiagonal_support(B; cutoff=cutoff)

    extra = support_all .& .!support_original

    extra_connections = Tuple{Int,Int}[]

    for j in axes(extra, 2)
        for i in axes(extra, 1)
            extra[i, j] || continue
            push!(extra_connections, (i, j))
        end
    end

    println("Extra directed two-step connections: ", length(extra_connections))

    return extra_connections
end
function dense_two_step_products(sites; T=ComplexF64)
    g = length(sites)

    S1, S2, S3 = _triangle_directional_shifts(sites, g; T=T)
    Sd1, Sd2, Sd3 = mpo_dag.((S1, S2, S3))

    shifts = (
        S1  = S1,
        S2  = S2,
        S3  = S3,
        Sd1 = Sd1,
        Sd2 = Sd2,
        Sd3 = Sd3,
    )

    products = Dict{Tuple{Symbol,Symbol},Matrix{T}}()

    for nameA in keys(shifts)
        for nameB in keys(shifts)
            P = product(shifts[nameA], shifts[nameB])
            products[(nameA, nameB)] = mpo_dense(sites, P)
        end
    end

    return products
end

function diagnose_extra_connections(sites,A,B,g; cutoff=1e-10)
    extra = extra_two_step_connections(A, B; cutoff=cutoff)

    products = dense_two_step_products(sites)

    for (i, j) in extra
        print("\nConnection $j → $i: $(index_to_digits(j, g; d=4)) -> $(index_to_digits(i, g; d=4)) ")

        found = false

        for ((nameA, nameB), P) in products
            amplitude = P[i, j]

            if abs(amplitude) > cutoff
                print(
                    "    ",
                    rpad("$(nameA) → $(nameB)", 14),
                )

                found = true
            end
        end

        found || println("    no individual product found")
    end

    return nothing
end
# CHECK HALDANE
# 1. Check if 3 directional Hopping mpo combine to directed hopping IPO
# 2. plot imaginary part of hopping
# 3. check spectrum against python code
function checkHaldane(; g=3, T=Float64, state_num=100)
    g=g
    sites = siteinds("Qudit", g; dim=4)
    H_1 = _filled_triangle_shift_mpo(sites; T=T)
    H_2 = sum(_triangle_directional_shifts(sites, g; T=T))
    H_1 = add(H_1, mpo_dag(H_1))
    H_2 = add(H_2, mpo_dag(H_2))
    p1, p2 = checkLattice(sites, H_1)
    p3, p4 = checkLattice(sites, H_2)

    hald = _haldane_hop_base4_mpo(sites)
    H3 = mpo_dense(hald, sites)
    print(size(H3))
    H3_imag = imag.(H3)
    p5 = plot_hamiltonian(H3_imag, g; d=4)

    H = H_haldane_base4_mpo(sites; mass=0.1, t2=-0.3)
    H4 = mpo_dense(H, sites)
    H4_real = real.(H4)
    H4_imag = imag.(H4)
    p6 = plot_hamiltonian(H4_real, g; d=4)
    p7 = plot_hamiltonian(H4_imag, g; d=4)

    λ = sort(real(eigvals(H4)))

    p8 = scatter(
        eachindex(λ),
        λ;
        xlabel="Index",
        ylabel="Energy",
        markersize=3,
        markerstrokewidth=0,
        legend=false,
        title="Spectrum",
        # xlim=(300,700),
        # ylim=(-1,1)
    )

    vline!([state_num])

    F = eigen(Hermitian(H4))
    order = sortperm(F.values)
    λ = F.values[order]
    V = F.vectors[:, order]
    
    ψ = V[:, state_num]
    density = abs2.(ψ)
    
    poss, _ = positions(g, 4)
    
    p9 = scatter(
        poss[:, 1],
        poss[:, 2];
        marker_z=density,
        markersize=5,
        markerstrokewidth=0,
        aspect_ratio=:equal,
        axis=false,
        legend=false,
        colorbar_title="|ψᵢ|²",
    )

    # println(sort(unique(round.((H4[abs.(real.(H4)).>1e-12]), digits=6))))

    return [p1, p2, p3, p4, p5, p6, p7, p8, p9]
end



# CHECK SEMENOFF MASS
function checkSemenoff(; g=3)
    sites = siteinds("Qudit", g; dim=4)
    H = _semenoff_mass_base4_mpo(sites, mass=10)

    Hdense = mpo_dense(sites, H)
    N = size(Hdense, 1)
    p1 = heatmap(
        0:N-1,
        0:N-1,
        real.(Hdense),
        yflip=true,
        aspect_ratio=:equal,
        color = :brg, # cgrad([:white, :black]),
        axis = false,
        grid = false,
    )

    poss, words = positions(g, 4)
    p2 = plot(
        aspect_ratio=:equal,
        legend=false,
        xlabel="x",
        ylabel="y",
        title="Semenoff mass"
    )
    scatter!(
        poss[:, 1],
        poss[:, 2];
        marker=:circle,
        markersize=2,
        marker_z=diag(Hdense),
        color=:brg, 
    )
    print(maximum(diag(Hdense)))

    return p1, p2
end

function benchMarkFracHald_dos(params, num; Nmom=50, Emin=-10, Emax=10)
    g    = 5
    T, c = ComplexF64, 1e-10
    sites = siteinds("Qudit", g; dim=4)

    outdir = resultsdir("FracHald_g=$g", "benchmark$num")
    mkpath(outdir)

    file = joinpath(outdir, "003_benchmark_dos.jld2")

    if !isfile(file)
        println("Calculating small size benchmark and saving to: \n      ", outdir)
        H_mpo, params = H_fractal_haldane_mpo(
            sites, 
            mass=params.mass, 
            t=params.t,
            t2=params.t2, 
            l1=params.l1, 
            l2=params.l2, 
            phi=params.phi, 
            T=T, cutoff=c, 
            scale=params.scale
        )

        JLD2.jldsave(joinpath(outdir, "000_Hamil_metadata.jld2"); params = params)
        
        KPM_save_Tn(sites, H_mpo, outdir; xmax=5000, Nmom=Nmom, Emin=Emin, Emax=Emax, cutoff=c, T=T, alg="zipup", alg2="densitymatrix")

        Tns = MPO[]
        for i in 1:Nmom
            Tn = load_Tn(i-1, outdir; device=:cpu)
            push!(Tns, Tn) 
        end

        metadata_file = joinpath(outdir, "001_KPM_metadata.jld2")
        metadata = JLD2.load(metadata_file)
        scale, center = real(metadata["scale"]), real(metadata["center"])
        
        p0, energies, dos, trace_moments = plot_dos_from_kpm_mpos(
            Tns;
            scale=scale,
            center=center,
            Emin=center - 0.99scale,
            Emax=center + 0.99scale,
            nE=5000,
        )

        JLD2.jldsave(joinpath(outdir, "003_benchmark_dos.jld2"); dos = dos)
    else
        data = JLD2.load(file)
        dos = data["dos"]
    end

    return dos
end