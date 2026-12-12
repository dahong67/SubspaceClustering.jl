# Precompilation workload to reduce time-to-first-execution (TTFX)

@setup_workload begin
    rng = Xoshiro(12)
    T = Float64

    D, N = 5, 20
    X = randn(rng, T, D, N)
    d = [2, 3, 4]

    @compile_workload begin
        with_logger(NullLogger()) do
            kss(X, d; rng)
            kas(X, d; rng)
            return tsc(X, length(d); rng)
        end
    end
end
