# E0033 training-data generator.
# Copied from experiments/minkowski64-pilot/generate.jl with two changes:
# 1. Cover links come from CausalSets' own SparseLinksCauset (local CausalSets.jl), so
#    CausalSetZoology is not needed.
# 2. Samples are generated on Julia threads and written in sample order. Each sample is
#    seeded independently with Xoshiro(seed + sample), so the output bytes do not depend
#    on the thread count.
# The output format and every validity check are unchanged.
using CausalSets
using Random: Xoshiro

function sample_links(sample, n, seed, manifold, diamond)
    atoms = CausalSets.generate_sprinkling(manifold, diamond, n; rng=Xoshiro(seed + sample))
    causal_order = CausalSets.ManifoldCauset(manifold, atoms)
    links = CausalSets.SparseLinksCauset(causal_order).future_links
    @assert length(atoms) == length(links) == n
    edges = Tuple{Int32,Int32}[]
    for (source, neighbors) in enumerate(links), destination in neighbors
        @assert 1 <= source < destination <= n
        @assert atoms[source][1] < atoms[destination][1]
        push!(edges, (Int32(source - 1), Int32(destination - 1)))
    end
    for source in 1:n
        reached = falses(n)
        for destination in sort(links[source])
            @assert !reached[destination] # Sorted neighbors must all be covers.
            reached[destination] = true
            for node in destination:n
                reached[node] || continue
                reached[links[node]] .= true
            end
        end
        @assert all(reached[target] == CausalSets.in_past_of(causal_order, source, target)
                    for target in (source + 1):n)
    end
    return edges
end

function generate(path, count, n, seed)
    manifold = CausalSets.MinkowskiManifold{2}()
    diamond = CausalSets.CausalDiamondBoundary{2}(1.0)
    results = Vector{Vector{Tuple{Int32,Int32}}}(undef, count)
    Threads.@threads for sample in 1:count
        results[sample] = sample_links(sample, n, seed, manifold, diamond)
    end
    open(path, "w") do io
        write(io, htol(Int32(count)), htol(Int32(n)), htol(Int32(seed)))
        for edges in results
            write(io, htol(Int32(length(edges))))
            for (source, destination) in edges
                write(io, htol(source), htol(destination))
            end
        end
    end
end

start = time()
path, count, size, seed = ARGS
generate(path, parse(Int, count), parse(Int, size), parse(Int, seed))
println("Validated and exported $count graphs in ", time() - start, " s on ", Threads.nthreads(), " threads")
println("Julia ", VERSION, ", CausalSets ", pkgversion(CausalSets), " at ", pkgdir(CausalSets))
