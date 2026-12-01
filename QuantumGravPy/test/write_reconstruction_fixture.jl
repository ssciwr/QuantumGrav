using Zarr

include(joinpath(@__DIR__, "..", "..", "QuantumGrav.jl", "src", "save_data.jl"))

counts = Int32[3, 4, 1, 5]
width = 7
# Julia Zarr reverses the dimensions for its on-disk representation.
# [destination, source, sample] in Julia becomes [sample, source, destination].
links = zeros(UInt8, width, width, length(counts))
for (sample, edges) in enumerate((((1, 2), (2, 3)), ((1, 2), (1, 3), (2, 4), (3, 4))))
    for (source, destination) in edges
        links[destination, source, sample] = 1
    end
end
adjacency = copy(links)
adjacency[3, 1, 1] = 1
adjacency[4, 1, 2] = 1
# Deliberately nonzero padding and distinct node labels exercise trimming.
links[7, 7, 1] = 9
labels = reshape(Int32.(1:(width * length(counts))), width, length(counts))

group = Zarr.zgroup(
    Zarr.DirectoryStore(only(ARGS));
    attrs = Dict(
        "schema" => "qg-reconstruction-padded-v1",
        "matrix_orientation" => "source_row_destination_column",
    ),
)
dict_to_zarr(
    group,
    Dict(
        "atomcount" => counts,
        "link_matrix" => links,
        "adjacency_matrix" => adjacency,
        "node_label" => labels,
    ),
)
