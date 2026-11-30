## Algorithm: KAS

# Result type

"""
    KASResult{
        TUb<:Union{AbstractFloat,Complex{<:AbstractFloat}},
        TU<:AbstractVector{<:AbstractMatrix{TUb}},
        Tb<:AbstractVector{<:AbstractVector{TUb}},
        Tc<:AbstractVector{<:Integer},
        T<:Real}

The output of [`kas`](@ref).

# Fields
- `U::TU`: vector of affine space basis matrices `U[1],...,U[K]`
- `b::Tb`: vector of bias vectors `b[1],...,b[K]`
- `c::Tc`: vector of cluster assignments `c[1],...,c[N]`
- `iterations::Int`: number of iterations performed
- `totalcost::T`: final value of total cost function
- `counts::Vector{Int}`: vector of cluster sizes `counts[1],...,counts[K]`
- `converged::Bool`: final convergence status
"""
struct KASResult{
    TUb<:Union{AbstractFloat,Complex{<:AbstractFloat}},
    TU<:AbstractVector{<:AbstractMatrix{TUb}},
    Tb<:AbstractVector{<:AbstractVector{TUb}},
    Tc<:AbstractVector{<:Integer},
    T<:Real,
}
    U::TU
    b::Tb
    c::Tc
    iterations::Int
    totalcost::T
    counts::Vector{Int}
    converged::Bool
end

# Main function

"""
    kas(X::AbstractMatrix{<:Number}, d::AbstractVector{<:Integer};
        maxiters = 100,
        rng = default_rng(),
        init = [(randsubspace(rng, float(eltype(X)), size(X, 1), di), zeros(float(eltype(X)), size(X, 1))) for di in no_offset_view(d)],
        showprogress = false)

Cluster the `N` data points in the `D×N` data matrix `X`
into `K` clusters via the **K**-**a**ffine-**s**paces (KAS) algorithm
with corresponding `K` affine space dimensions in `d`.
`X`, `d`, and `init` (including its basis matrices and bias vectors) may have offset axes. The dimensions in `d` and the initial basis–bias pairs in `init` are matched by position.
Output is a [`KASResult`](@ref) containing the resulting
cluster assignments `c[1],...,c[N]`,
affine space basis matrices `U[1],...,U[K]`,
bias vectors `b[1],...,b[K]`,
and metadata about the algorithm run.
The returned bases, bias vectors, and assignments use one-based indexing. `c[i]` gives the cluster assignment for *i*th column of `X` in input order.

KAS seeks cluster assignments `c[1],...,c[N]`, affine space basis matrices
`U[1],...,U[K]`, and bias vectors `b[1],...,b[K]` that minimize the following
total cost. Here, ``x_i`` is the *i*th column of `X` in input order.
```math
\\sum_{i=1}^N \\| x_i - (U[c[i]] U[c[i]]' (x_i - b[c[i]]) + b[c[i]]) \\|_2^2
```

# Keyword arguments
- `maxiters::Integer = 100`: maximum number of iterations
- `rng::AbstractRNG = default_rng()`: random number generator
    (used when reinitializing the affine space for an empty cluster)
- `init::AbstractVector{<:Tuple{<:AbstractMatrix{TUb},<:AbstractVector{TUb}}}
    = [(randsubspace(rng, float(eltype(X)), size(X, 1), di), zeros(float(eltype(X)), size(X, 1))) for di in no_offset_view(d)]`:
    vector of `K` initial pair of affine space basis matrices containing `U[1],...,U[K]`
    and bias vectors containing `b[1],...,b[K]`
    where `TUb` is a floating point type.
- `showprogress::Bool = false`: whether to log progress during the algorithm run

See also [`KASResult`](@ref).
"""
function kas(
    X::AbstractMatrix{<:Number},
    d::AbstractVector{<:Integer};
    maxiters::Integer = 100,
    rng::AbstractRNG = default_rng(),
    init::AbstractVector{<:Tuple{<:AbstractMatrix{TUb},<:AbstractVector{TUb}}} = [
        (
            randsubspace(rng, float(eltype(X)), size(X, 1), di),
            zeros(float(eltype(X)), size(X, 1)),
        ) for di in no_offset_view(d)
    ],
    showprogress::Bool = false,
) where {TUb<:Union{AbstractFloat,Complex{<:AbstractFloat}}}
    if Base.has_offset_axes(X, d, init) || any(Base.splat(Base.has_offset_axes), init)
        @warn "KAS returns one-based affine space bases, bias vectors, and cluster assignments."
    end

    X = no_offset_view(X)
    d = no_offset_view(d)
    init = no_offset_view(init)

    Uinit = map(no_offset_view ∘ first, init)
    binit = map(no_offset_view ∘ last, init)

    # Extract sizes and check that they agree
    K = (only ∘ unique)([length(d), length(Uinit), length(binit)])
    D = (only ∘ unique)([size(X, 1); size.(Uinit, 1); length.(binit)])

    # Check affine space dimensions
    for k in 1:K
        d[k] == size(Uinit[k], 2) || throw(
            ArgumentError(
                "Basis matrix initialization `Uinit[$k]` must have `d[$k]=$(d[k])` columns.",
            ),
        )
        0 <= d[k] <= D || throw(
            DimensionMismatch(
                "Affine space dimension `d[$k]=$(d[k])` must be between `0` and `D=$D`.",
            ),
        )
        length(binit[k]) == D || throw(
            ArgumentError(
                "Bias vector initialization `binit[$k]` must be of length `D=$D`.",
            ),
        )
    end

    # Check maxiters
    maxiters >= 0 || throw(
        ArgumentError(
            "Maximum number of iterations must be nonnegative. Got `maxiters=$maxiters`.",
        ),
    )

    # Initialize model parameters
    U = deepcopy(Uinit)
    b = deepcopy(binit)
    c = kas_assign_clusters(U, b, X)

    # Main loop
    cprev = copy(c)
    iterations, converged = 0, false
    log_every = max(1, maxiters ÷ 100)
    @withprogressif showprogress while iterations < maxiters && !converged
        iterations += 1

        # Update affine space basis matrices and bias vectors
        for k in 1:K
            inds = findall(==(k), c)
            if !isempty(inds)
                U[k], b[k] = kas_estimate_affinespace(view(X, :, inds), d[k])
            else
                @warn "Empty cluster detected at iteration $iterations - reinitializing the affine space. Consider reducing the number of clusters."
                randsubspace!(rng, U[k])
                fill!(b[k], zero(eltype(b[k])))
            end
        end

        # Update cluster assignments
        kas_assign_clusters!(c, U, b, X)

        # Check for convergence
        if cprev == c
            @info "Converged after $iterations $(iterations == 1 ? "iteration" : "iterations")."
            converged = true
        end
        copyto!(cprev, c)

        # Log progress
        if iterations % log_every == 0
            @logprogressif showprogress iterations / maxiters
        end
    end

    # Compute final counts and costs
    counts = [count(==(k), c) for k in 1:K]
    costs = [
        sum(abs2, (xi - b[c[i]])) - sum(abs2, U[c[i]]' * (xi - b[c[i]])) for
        (i, xi) in pairs(eachcol(X))
    ]

    return KASResult(U, b, c, iterations, sum(costs), counts, converged)
end

# Subroutines

"""
    kas_assign_clusters(U, b, X)

Assign the `N` data points in `X` to the `K` affine spaces in `(U,b)`
and return a vector of the assignments.

See also [`kas_assign_clusters!`](@ref), [`kas`](@ref).
"""
kas_assign_clusters(U, b, X) =
    kas_assign_clusters!(similar(Vector{Int}, (axes(X, 2),)), U, b, X)

"""
    kas_assign_clusters!(c, U, b, X)

Assign the `N` data points in `X` to the `K` affine spaces in `(U,b)`,
update the vector of assignments `c`,
and return this vector of assignments.

See also [`kas_assign_clusters`](@ref), [`kas`](@ref).
"""
function kas_assign_clusters!(c, U, b, X)
    for (i, xi) in pairs(eachcol(X))
        c[i] = argmin(
            sum(abs2, (xi - b[k])) - sum(abs2, U[k]' * (xi - b[k])) for k in eachindex(U)
        )
    end
    return c
end

"""
    kas_estimate_affinespace(Xk, dk)

Return `dk`-dimensional affine space that best fits the data points in `Xk`.

See also [`kas`](@ref).
"""
function kas_estimate_affinespace(Xk, dk)
    bhat = mean(eachcol(Xk))
    Uhat = svd!(Xk .- bhat; full = true).U[:, 1:dk]
    return Uhat, bhat
end
