function _check_redshift_window(minimum_redshift, maximum_redshift, num_nodes)
    0 <= minimum_redshift < maximum_redshift < Inf ||
        throw(ArgumentError(
            "redshift bounds must be finite and satisfy 0 <= minimum < maximum",
        ))
    num_nodes > 0 || throw(ArgumentError("the number of redshift nodes must be positive"))
    return nothing
end
