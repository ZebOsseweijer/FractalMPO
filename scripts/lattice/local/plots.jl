using Plots, Plots.PlotMeasures

using FractalMPO
using LinearAlgebra, JLD2

function plot_hamiltonian(H::AbstractMatrix, L::Integer; d=3, cutoff::Real=1e-10, show_labels::Bool=false, ms=1, lw=1, arrows=true)
    N = d^L

    @assert size(H, 1) == size(H, 2) "H must be square."
    @assert size(H, 1) == N "For g=$L, H must have size $N × $N."
    
    poss, words = positions(L, d)

    plt = plot(
        aspect_ratio=:equal,
        legend=false,
        xlabel="x",
        ylabel="y",
        title="Sierpiński lattice, g = $L",
        dpi=600
    )
    
    clims = (-π, π)
    grad = cgrad(:hsv)

    # Draw every undirected connection once.
    for i in 1:N-1
        xi = poss[i, 1]
        yi = poss[i, 2]

        for j in i+1:N
            hij, hji = H[i,j], H[j,i]

            if abs(hij) > cutoff || abs(hji) > cutoff
                xj = poss[j, 1]
                yj = poss[j, 2]
                

                phase = angle(hji)
                t = (phase + π) / (2π)
                t = abs(hji)*pi
                c = grad[t]

                width = lw * abs(hji)

                plot!(
                    plt,
                    [xi, xj],
                    [yi, yj];
                    linewidth=width,
                    linecolor = c,
                    clims = clims,
                )
                if arrows
                    # Small arrow around the middle of the bond.
                    # Direction corresponds to i -> j, i.e. H[i,j].
                    α = 0.42
                    β = 0.58

                    plot!(
                        plt,
                        [
                            xi + α*(xj-xi),
                            xi + β*(xj-xi),
                        ],
                        [
                            yi + α*(yj-yi),
                            yi + β*(yj-yi),
                        ];
                        linewidth=width,
                        linecolor=c,
                        arrow=true,
                        label=false,
                    )
                end
            end
        end
    end

    scatter!(
        poss[:, 1],
        poss[:, 2];
        marker=:circle,
        markersize=ms,
        markerstrokewidth=0,
        marker_z=real.(diag(H)),
        color=:brg, 
    )

    scatter!(
        plt,
        [poss[1,1]],
        [poss[1,2]];
        marker_z = [0],
        markersize = 0,
        color = grad,
        clims = clims,
        colorbar = true,
        colorbar_title = "Hopping",
        label = false,
    )

    if show_labels
        labels = [join(word) for word in words]

        annotate!(
            plt,
            poss[:, 1],
            poss[:, 2],
            text.(labels, 7)
        )
    end

    return plt
end


function full_LDOS_at_E(sites, H::MPO, Etarget; Nmom=200,
                        nE=1001, Emin=:none, Emax=:none,
                        xmax=1000000, cutoff=1e-10, T=Float64, 
                        trunc1=false, trunc2=true, alg="naive")
    
    energies, ρ, _, bond_dims = ldos_kpm_tn(sites, H; Emin=Emin, Emax=Emax, Nmom=Nmom, nE=nE,
                                    xmax=xmax, cutoff=cutoff, trunc1=trunc1, 
                                    trunc2=trunc2, alg=alg, T=T)

    g, d = length(sites), dim(first(sites))

    iE = argmin(abs.(energies .- Etarget))
    Eactual = energies[iE]
    ldos_E = @views ρ[:, iE]

    # Sierpiński coordinates in the same ordering as the Hamiltonian basis
    pos, _ = positions(g, d)
    x = pos[:, 1]
    y = pos[:, 2]

    # Panel 1: LDOS versus linear site index
    p3 = bar(
        0:length(ldos_E)-1, ldos_E;
        xlabel = "site index",
        ylabel = "LDOS",
        title = "Linear ordering",
        legend = false,
    )

    # Panel 2: LDOS on the Sierpiński triangle
    p4 = scatter(
        x, y;
        marker_z = ldos_E,
        markersize = 4,
        markerstrokewidth = 0,
        color = :plasma,
        colorbar_title = "LDOS",
        aspect_ratio = :equal,
        axis = false,
        grid = false,
        legend = false,
        colorbar= true,
        background_color=:black
    )

    p = plot(
        p3,
        p4;
        layout = (1, 2),
        size = (1000, 420),
        # plot_title = "LDOS at E = $(round(Eactual, digits=4))",
    )

    println("\n", bond_dims)
    println("Requested energy: ", Etarget)
    println("Actual grid energy: ", Eactual)

    return p

end

function full_LDOS_1D(sites, H::MPO; Nmom=200,
        nE=1001, Emin=-10, Emax=10,
        xmax=1000000, cutoff=1e-10,
        T=Float64, trunc1=false, trunc2=true, alg="naive")

    energies, ρ, _, dims = ldos_kpm_tn(sites, H;
        Nmom=Nmom, nE=nE, Emin=Emin, Emax=Emax,
        xmax=xmax, cutoff=cutoff, T=T,
        trunc1=trunc1, trunc2=trunc2, alg=alg)

    println("\n", dims)

    p1 = heatmap(
        1:size(ρ, 1),
        energies,
        ρ',
        xlabel="site",
        ylabel="E",
        title="LDOS",
        legend=false,
        colorbar=true
    )
    
    return p1
end


function plot_kpm_scaling(; d=3, Nmoms=[150, 250, 500, 750], grange=2:16, Emin=:none, Emax=:none, xmax=100000, cutoff=1e-5, do_gc=true, overwrite=false, T=Float32,  Hfunc_kwargs...)
    if d == 3 
        name = "Sierpiński-gasket"
        Hfunc = sierpinski_gasket_mpo
    elseif d == 4 
        name = "Sierpiński-potential"
        Hfunc = H_sier_pot_mpo 
    end

    input_dir=resultsdir("KPM_scaling")
    mkpath(input_dir)
    filename = joinpath(
            input_dir,
            "$name"*"_KPM_scaling_Nmom",
        )

    println("plotting", filename)
    flush(stdout)

    Nmom_calc=[]
    not_done = false
    gs = collect(grange)
    all_results = Vector{NamedTuple}(undef, length(Nmoms))

    for (i, Nmom) in enumerate(Nmoms)
        filename2 = filename*"=$Nmom.jld2"

        if isfile(filename2) && !overwrite
            println("Loading existing result for Nmom = $Nmom")
            println("$filename2\n")

            loaded = JLD2.load(filename2)
            result = loaded["result"]

            # Check that the stored calculation used the requested generation range.
            if result.g != gs
                println(
                    "Existing file for Nmom=$Nmom uses generation range " *
                    "$(result.g), but the requested range is $gs.\n" *
                    "This has triggered a recalculation",
                )
                push!(Nmom_calc, Nmom)
                not_done = true
            end

            all_results[i] = result
            continue
        else 
            push!(Nmom_calc, Nmom)
            not_done = true
        end
    end

    if not_done
        calculate_kpm_scaling(Hfunc, d, filename; Nmoms=Nmom_calc,
                                grange=grange, Emin=Emin, Emax=Emax, 
                                xmax=xmax, cutoff=cutoff, T=T, do_gc=do_gc, 
                                Hfunc_kwargs...)

        println("calculation ran, rerun for figure...")
    end
    
    plt = _plot_kpm_scaling(all_results, d)
    savefig(
        plt,
        joinpath(
            input_dir,
            "$name"*"_KPM_scaling.pdf",
        ),
    )    
    return plt
end


function _plot_kpm_scaling(all_results, d)
    (d==3) && (name = "Sierpiński-gasket")
    (d==4) && (name = "Sierpiński-potential")

    p_bond_vs_g = plot(
        xlabel="g",
        ylabel="χmax",
        title="Bond dimension vs depth",
        legend=:topleft,
    )

    p_bond_vs_mom = plot(
        xlabel="Nmom",
        ylabel="χmax",
        title="Bond dimension vs moments",
        legend=:topleft,
    )

    p_time = plot(
        xlabel="g",
        ylabel="computation time (s)",
        title="Computation time vs depth",
        yscale=:log10,
        legend=:topleft,
    )

    # ------------------------------------------------------------
    # middle and right panels:
    # each line corresponds to a fixed Nmom
    # ------------------------------------------------------------
    for result in all_results
        label = "Nmom = $(result.Nmom)"

        plot!(
            p_bond_vs_g,
            result.g,
            result.max_bond_dim;
            marker=:circle,
            linewidth=2,
            label=label,
        )

        plot!(
            p_time,
            result.g,
            result.computation_time;
            marker=:circle,
            linewidth=2,
            label=label,
        )
    end

    # ------------------------------------------------------------
    # left panel:
    # each line corresponds to a fixed generation g
    # ------------------------------------------------------------
    all_gs = sort(unique(vcat([result.g for result in all_results]...)))
    all_Nmoms = sort([result.Nmom for result in all_results])

    for g in all_gs
        Nmoms_for_g = Int[]
        maxdims_for_g = Int[]

        for result in all_results
            ig = findfirst(==(g), result.g)

            if ig !== nothing
                push!(Nmoms_for_g, result.Nmom)
                push!(maxdims_for_g, result.max_bond_dim[ig])
            end
        end

        # Sort points by Nmom before drawing the line.
        order = sortperm(Nmoms_for_g)

        plot!(
            p_bond_vs_mom,
            Nmoms_for_g[order],
            maxdims_for_g[order];
            marker=:circle,
            linewidth=2,
            label="g = $g",
        )
    end

    plot!(p_bond_vs_g; xticks=all_gs)
    plot!(p_bond_vs_mom; xticks=all_Nmoms)
    plot!(p_time; xticks=all_gs)

    p_total = plot(
        p_bond_vs_mom,
        p_bond_vs_g,
        p_time;
        layout=(1, 3),
        size=(1500, 440),
        left_margin = 3Plots.mm,
        bottom_margin = 2Plots.mm,
        plot_title="$name KPM scaling",
    )
    return p_total
end


function plot_kpm_bonddim_vs_order(; d=3, L::Integer=14, Nmom=1000, xmax=1000000, Emin=-5.0, Emax=5.0, cutoff=1e-9, overwrite=false, T=Float32, alg="naive", Hfunc_kwargs...)
    if d==3 
        name = "Sierpiński-gasket"
        Hfunc = sierpinski_gasket_mpo
    elseif d==4 
        name = "Sierpiński-potential"
        Hfunc = H_sier_pot_mpo
    end
    
    output_dir=resultsdir("KPM_scaling")
    filename = joinpath(
            output_dir,
            "$name"*"_KPM_Xmax_vs_Nmom_$L.jld2",
        )

    if isfile(filename) && !overwrite
        println("Loading existing result for Nmom = $Nmom")
        println("$filename\n")

        loaded = JLD2.load(filename)
        dims = loaded["dims"]
    else
        calc_kpm_bonddim_vs_order(Hfunc, d, L; cutoff=cutoff, T=T, filename=filename,
                                    Nmom=Nmom, xmax=xmax, Emin=Emin, Emax=Emax, alg=alg,
                                    Hfunc_kwargs...)

        loaded = JLD2.load(filename)
        dims = loaded["dims"]
    end

    orders = 0:Nmom-1
    dim_matrix = hcat(dims...)
    max_dims = vec(maximum(dim_matrix; dims=1))
    
    nbonds = size(dim_matrix, 1)
    grad = cgrad(:gist_ncar, nbonds; categorical=true)
    colors = grad[1:nbonds]

    p_chi = plot(
        xlabel = "Tₙ",
        ylabel = "χ",
        title = "KPM bond growth, L = $L",
    )

    plot!(
        orders,
        max_dims;
        markersize=0,
        linewidth=5,
        color=:black,
        label=false,
    )

    for b in 1:nbonds
        plot!(
            p_chi,
            orders,
            dim_matrix[b, :];
            color=colors[b],
            linewidth=2,
            label=false,
        )
    end

    # Invisible points that generate the discrete colorbar
    scatter!(
        p_chi,
        fill(first(orders), nbonds),
        fill(first(ylims(p_chi)), nbonds);
        marker_z = 0:nbonds-1,
        markercolor = cgrad(:gist_ncar, nbonds; categorical=true),
        markersize = 0,
        markerstrokewidth = 0,
        clims = (-0.5, nbonds - 0.5),
        colorbar = true,
        colorbar_title = "Bond index",
        colorbar_ticks = (
            0:nbonds-1,
            string.(1:nbonds),
        ),
        label = false,
    )
    
    p_distribution = heatmap(
        1:size(dim_matrix, 1),
        orders,
        dim_matrix';
        xlabel = "MPO bond index",
        ylabel = "Tₙ",
        colorbar_title = "χ",
        title = "Bond dimensions along the MPO",
    )

    plt = plot(
        p_chi,
        p_distribution;
        layout = (2, 1),
        size=(550, 440),
        left_margin = 3Plots.mm,
        bottom_margin = 2Plots.mm,
        dpi = 300,
    )

    savefig(
        plt,
        joinpath(
            output_dir,
            "$name"*"_KPM_maxdim_moments.pdf",
        ),
    )    
    return plt
end



function plot_dos_from_kpm_mpos(
    Tn::AbstractVector{<:MPO};
    scale::Real,
    center::Real,
    Emin::Real=center - scale,
    Emax::Real=center + scale,
    nE::Integer=2000,
    T::Type=Float64,
    plot_kwargs...,
)
    energies = range(
        T(Emin),
        T(Emax);
        length=nE,
    )

    dos, moments = dos_from_kpm_mpos(
        Tn,
        energies,
        scale,
        center;
        T=T,
    )

    ylabel = "DOS" 

    p = plot(
        energies,
        dos;
        xlabel="Energy",
        ylabel=ylabel,
        label=false,
        linewidth=2,
        plot_kwargs...,
    )

    return p, energies, dos, moments
end