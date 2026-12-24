"""
    DEFAULT_Z_GRID

Redshift integration grid used when a caller does not pass one: 256 uniformly spaced
points on [0, 20], starting at 0. This is an analysis default of this package, not a
GWDistributions constant.
"""
const DEFAULT_Z_GRID = collect(LinRange(0.0, 20.0, 256))

function _check_redshift_window(minimum_redshift, maximum_redshift, num_nodes)
    0 <= minimum_redshift < maximum_redshift < Inf ||
        throw(ArgumentError(
            "redshift bounds must be finite and satisfy 0 <= minimum < maximum",
        ))
    num_nodes > 0 || throw(ArgumentError("the number of redshift nodes must be positive"))
    return nothing
end
