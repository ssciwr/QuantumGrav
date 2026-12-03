using CausalSets
using CausalSetZoology: SparseLinksCauset
using Random: Xoshiro

function generate(path, count, n, seed)
    manifold = CausalSets.MinkowskiManifold{2}()
    diamond = CausalSets.CausalDiamondBoundary{2}(1.0)
    open(path, "w") do io
        write(io, htol(Int32(count)), htol(Int32(n)), htol(Int32(seed)))
        for sample in 1:count
            atoms = CausalSets.generate_sprinkling(manifold, diamond, n; rng=Xoshiro(seed + sample))
            causal_order = CausalSets.ManifoldCauset(manifold, atoms)
            links = SparseLinksCauset(causal_order).future_links
            @assert length(atoms) == length(links) == n
            write(io, htol(Int32(sum(length, links))))
            for (source, neighbors) in enumerate(links), destination in neighbors
                @assert 1 <= source < destination <= n
                @assert atoms[source][1] < atoms[destination][1]
                write(io, htol(Int32(source - 1)), htol(Int32(destination - 1)))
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
        end
    end
end

start = time()
path, count, size, seed = ARGS
generate(path, parse(Int, count), parse(Int, size), parse(Int, seed))
println("Validated and exported $count graphs in ", time() - start, " s")
println("Julia ", VERSION, ", CausalSets ", pkgversion(CausalSets), ", CausalSetZoology ",
        pkgversion(parentmodule(SparseLinksCauset)))
