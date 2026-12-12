# Test No3 on the Alberti et al. (2023) record — ordinal-pattern majorization test of the
# Davis2021 SDE against the Maud Rise ChRM inclination record (36–25 Ma), WITHOUT any
# interpolation of the data.
#
# The record is sampled every 1 cm of depth (each core section with its own mm offset,
# plus a few near-duplicates and gaps). With a constant sedimentation rate that is one
# sample every dt_alb = 1 cm / sed_rate (= 1.667 kyr at 0.6 cm/kyr). So instead of
# interpolating onto a 1 kyr grid:
#   * samples closer than dup_cm are merged (averaged),
#   * consecutive samples dup_cm–max_step_cm apart count as one regular step of dt_alb,
#   * a larger step is a gap: it splits the record into segments,
#   * an ordinal pattern (m points, τ samples apart) is used only if all its points lie in
#     the same segment — every pattern is made of measured values only.
# The SDE is simulated directly with saveat = dt_alb, and τ is an integer number of samples
# for both, so model and data are compared on exactly the same time scale.
#
#   H0: the ordinal-pattern distribution of the model majorizes that of the record
#
# tested with the bootstrap majorization test of StatsOrdinalPatterns.jl (its internal
# steps, so that only the valid patterns of the record enter; with every pattern valid this
# is exactly `test_op_majorization`).
#
# Run (multithreaded θ loop):
#   julia -t auto --project=examples examples/tests/3_ordinal_pattern/main_alberti.jl
#
# Results are cached per θ in data/results_alberti/ with a stamp of every parameter that
# affects them; a θ is recomputed automatically when any changes (recompute = true forces it).
#
# Output: figures/alberti_summary.pdf
#   a) record, b) ACF and chosen delay, c) complexity vs τ (record and models),
#   d) Lorenz curves, e) entropy–complexity plane, f) p-value vs θ  (d–f at the chosen τ)

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using Svalinn
ENV["GKSwstype"] = "nul"
using Plots
using LaTeXStrings
using ComplexityMeasures
using ComplexityMeasures: lorenz_curve, entropy_complexity, entropy_complexity_curves
import StatsOrdinalPatterns as SOP
using Statistics: mean, std, median
using Random
using XLSX

default(fontfamily = "Computer Modern")

println("Running with $(Threads.nthreads()) thread(s)")
Threads.nthreads() == 1 &&
    @warn "Single thread: θ values will run sequentially. Start Julia with `-t auto` (see header)."

# ======================================================================================
# Parameters
# ======================================================================================
m_op      = 5
α_level   = 0.05
B_boot    = 10000
sampling  = :blockbootstrap          # or :multinomial (see main.jl)
block_size(τ) = (m_op - 1) * τ       # in samples

sed_rate     = 0.6     # cm/kyr, constant sedimentation rate (age model)
step_cm      = 1.0     # nominal sampling step of the record
dt_alb       = step_cm / sed_rate / 1000   # Ma per sample (≈ 1.667 kyr) — data AND model
dup_cm       = 0.5     # samples closer than this are merged (averaged)
max_step_cm  = 1.5     # a larger step is a gap (splits the record into segments)

acf_window_kyr = 50.0  # running mean removed before the ACF (same 50 kyr as PADM2M/Sint-2000)
τmax_acf       = 40    # samples
τ_override     = nothing   # set to an Int (samples) to bypass the ACF choice
τ_sweep        = 1:24      # samples (≈ 1.7–40 kyr), for panel c

model_burnin = 2.0     # Ma
model_span   = 50.0    # Ma kept after burn-in (= 3·10⁴ samples at dt_alb)
recompute    = false

data_dir    = joinpath(@__DIR__, "data")
results_dir = joinpath(data_dir, "results_alberti")
datasets_dir = joinpath(@__DIR__, "..", "..", "datasets")   # shared input data of the examples
fig_dir     = joinpath(@__DIR__, "figures")
mkpath(results_dir); mkpath(fig_dir)
const COL_ALB = colorant"#8e44ad"

vals(ds) = [v.value for v in ds.value]
to_kyr(τ) = 1000 * τ * dt_alb

# ordinal patterns as code sequences (StatsOrdinalPatterns' own encoder)
op_codes(x, τ) = SOP._op_codes(x, m_op, τ)
code_freqs(c)  = (p = zeros(factorial(m_op)); for k in c; p[k] += 1.0; end; p ./ length(c))
function HC_codes(c, τ)
    sc = StatisticalComplexity(; o = OrdinalPatterns(; m = m_op, τ = τ))
    C  = complexity(sc, Probabilities(code_freqs(c)))
    return (sc.entr_val[], C)
end

"Bootstrap p-value of H0: patterns `c_model` majorize patterns `c_obs` (code sequences)."
function majorization_pvalue(c_model::Vector{Int}, c_obs::Vector{Int}, τ)
    n_pat = factorial(m_op)
    p, q  = code_freqs(c_model), code_freqs(c_obs)
    nx, ny = length(c_model), length(c_obs)
    gaps_boot, bs = sampling === :blockbootstrap ?
        (SOP._bootstrap_gaps(c_model, c_obs, n_pat, B_boot, block_size(τ)), block_size(τ)) :
        (SOP._bootstrap_gaps(p, q, nx, ny, B_boot), 1)
    r = SOP._majorization_inference(SOP._lorenz_curve(p), SOP._lorenz_curve(q), gaps_boot,
                                    nx * ny / (nx + ny), α_level, 1.0, bs)
    return r.boot_pval
end

# ======================================================================================
# Data: samples in depth order, merged duplicates, segments between gaps (no interpolation)
# ======================================================================================
xs_alb = XLSX.readxlsx(joinpath(datasets_dir, "Albertietal-SI-data.xlsx"))["Foglio1"]
depth_cm, incl = Float64[], Float64[]
for r in 2:XLSX.get_dimension(xs_alb).stop.row_number
    dv, iv = xs_alb[r, 1], xs_alb[r, 2]
    (dv === missing || iv === missing) && continue
    push!(depth_cm, 100 * dv); push!(incl, iv)
end
o = sortperm(depth_cm); depth_cm, incl = depth_cm[o], incl[o]
n_raw = length(depth_cm)

# merge samples closer than dup_cm (mean depth and inclination)
d_m, x_alb = Float64[], Float64[]
let i = 1
    while i <= n_raw
        j = i
        while j < n_raw && depth_cm[j + 1] - depth_cm[i] < dup_cm
            j += 1
        end
        push!(d_m, mean(depth_cm[i:j])); push!(x_alb, mean(incl[i:j]))
        i = j + 1
    end
end
steps   = diff(d_m)
seg_alb = [1; 1 .+ cumsum(steps .> max_step_cm)]           # segment id of each sample
age_alb = (d_m .- d_m[1]) ./ sed_rate ./ 1000              # Ma below top of the section
n_seg   = seg_alb[end]
seg_len = [count(==(s), seg_alb) for s in 1:n_seg]
println("Alberti et al.: $n_raw raw samples -> $(length(x_alb)) after merging duplicates (< $dup_cm cm); " *
        "steps ≤ $max_step_cm cm: $(count(steps .<= max_step_cm)) (median $(round(median(steps), digits = 2)) cm), " *
        "gaps: $(n_seg - 1) -> $n_seg segments (longest $(maximum(seg_len)) samples); " *
        "dt = $(round(1000dt_alb, digits = 3)) kyr per sample")

"Valid patterns at delay τ: all m_op points in the same segment."
alb_mask(τ) = [seg_alb[k] == seg_alb[k + (m_op - 1) * τ] for k in 1:length(x_alb) - (m_op - 1) * τ]
alb_codes(τ) = op_codes(x_alb, τ)[alb_mask(τ)]

# ACF of |x| (detrended by subtracting a running mean of width `window`), computed within
# segments only — the running mean and every lagged pair stay inside one segment.
function acf_segments(x, seg, τmax, window)
    a, n, half = abs.(x), length(x), window ÷ 2
    ā = [mean(a[j] for j in max(1, i - half):min(n, i + half) if seg[j] == seg[i]) for i in 1:n]
    ac = a .- ā
    den = sum(abs2, ac)
    return [sum(ac[i] * ac[i + τ] for i in 1:n - τ if seg[i] == seg[i + τ]; init = 0.0) / den for τ in 1:τmax]
end
acf_window = round(Int, acf_window_kyr / to_kyr(1))
acf_alb    = acf_segments(x_alb, seg_alb, τmax_acf, acf_window)
# last lag with ACF > 0 before the first zero crossing (fallback: lag with ACF closest to 0)
τ_acf = let τsel = argmin(abs.(acf_alb))
    for τ in 2:τmax_acf
        if acf_alb[τ - 1] > 0 && acf_alb[τ] <= 0
            τsel = τ - 1; break
        end
    end
    τsel
end
τ_alb = τ_override === nothing ? τ_acf : τ_override
c_alb = alb_codes(τ_alb)
println("ACF (running mean $acf_window samples ≈ $(round(acf_window * to_kyr(1), digits = 1)) kyr): " *
        "last lag with ACF > 0 = $τ_acf samples = $(round(to_kyr(τ_acf), digits = 2)) kyr; using τ = $τ_alb " *
        "samples = $(round(to_kyr(τ_alb), digits = 2)) kyr" * (τ_override === nothing ? "" : " (override)") *
        "; $(length(c_alb)) / $(length(x_alb) - (m_op - 1) * τ_alb) patterns inside segments")
HC_alb_sweep = [HC_codes(alb_codes(τ), τ) for τ in τ_sweep]

# ======================================================================================
# Calibrated (θ, σ) grid
# ======================================================================================
sigma_calibration_file = joinpath(@__DIR__, "..", "data", "sigma_calibration.txt")
isfile(sigma_calibration_file) ||
    error("sigma_calibration.txt not found — run examples/tests/calibrate_sigma_theta.jl first.")
rows = NamedTuple[]
open(sigma_calibration_file) do io
    readline(io)
    for line in eachline(io)
        isempty(line) && continue
        c = split(line, '\t')
        c[6] == "true" && push!(rows, (theta = parse(Float64, c[2]), sigma = parse(Float64, c[3])))
    end
end
sort!(rows; by = r -> r.theta)
n_grid = length(rows)
println("Loaded $n_grid calibrated (θ, σ) points")

# ======================================================================================
# Simulation (saveat = dt_alb) + test per θ (cached)
# ======================================================================================
const SEP = "\n---\n"
res_file(iθ) = joinpath(results_dir, "theta_$(lpad(iθ, ndigits(n_grid), '0')).txt")
stamp(iθ) = join(["theta = $(rows[iθ].theta)", "sigma = $(rows[iθ].sigma)", "m = $m_op",
                  "alpha = $α_level", "B = $B_boot", "sampling = $sampling",
                  "dt_alb = $dt_alb", "tau = $τ_alb", "block_size = $(block_size(τ_alb))",
                  "model_burnin = $model_burnin", "model_span = $model_span",
                  "dup_cm = $dup_cm", "max_step_cm = $max_step_cm", "n_valid_patterns = $(length(c_alb))",
                  "tau_sweep = $τ_sweep"], "\n")
cache_ok(iθ) = !recompute && isfile(res_file(iθ)) &&
               sort(split(first(split(read(res_file(iθ), String), SEP)), '\n')) == sort(split(stamp(iθ), '\n'))
n_stale = count(!cache_ok(iθ) for iθ in 1:n_grid)
println(n_stale == 0 ? "All θ cached" : "$n_stale of $n_grid θ to (re)compute")
plog_lock = ReentrantLock()
plog(msg) = lock(() -> println(msg), plog_lock)

Threads.@threads for iθ in 1:n_grid
    cache_ok(iθ) && continue
    θ, σ = rows[iθ].theta, rows[iθ].sigma
    ds = simulate(; model = :Davis2021, tspan = (-(model_span + model_burnin), 0.0), θ = θ, σ = σ,
                  saveat = dt_alb, seed = iθ)
    x  = vals(ds)[end - round(Int, model_span / dt_alb):end]   # drop burn-in
    Random.seed!(20_000 + iθ)
    cx = op_codes(x, τ_alb)
    p  = majorization_pvalue(cx, c_alb, τ_alb)
    H, C = HC_codes(cx, τ_alb)
    sw = [HC_codes(op_codes(x, τ), τ) for τ in τ_sweep]
    body = join(["p\t$p", "H\t$H", "C\t$C", "probs\t$(join(code_freqs(cx), ','))",
                 "sweep_H\t$(join(first.(sw), ','))", "sweep_C\t$(join(last.(sw), ','))"], "\n")
    write(res_file(iθ), stamp(iθ) * SEP * body)
    plog("θ = $(round(1000θ, sigdigits = 3)) kyr: p = $(round(p, sigdigits = 3))")
end

read_body(file) = Dict(split(l, '\t'; limit = 2) for l in split(last(split(read(file, String), SEP)), '\n'))
results = map(1:n_grid) do iθ
    kv = read_body(res_file(iθ))
    (theta = rows[iθ].theta, p = parse(Float64, kv["p"]), H = parse(Float64, kv["H"]),
     C = parse(Float64, kv["C"]), probs = parse.(Float64, split(kv["probs"], ',')),
     sweep_H = parse.(Float64, split(kv["sweep_H"], ',')), sweep_C = parse.(Float64, split(kv["sweep_C"], ',')))
end
println("\nθ (kyr)   p (τ = $(round(to_kyr(τ_alb), digits = 2)) kyr)")
for r in results
    println("  $(rpad(round(1000 * r.theta, sigdigits = 3), 8)) $(round(r.p, sigdigits = 3))" *
            (r.p < α_level ? "  (reject)" : ""))
end

# ======================================================================================
# Figure (style as main.jl / PIML-reversals figure6.jl; legend outside the panels)
# ======================================================================================
theta0_pos  = findfirst(r -> r.theta == 0.0, results)
nonzero_pos = findall(r -> r.theta > 0, results)
θky         = [1000 * results[k].theta for k in nonzero_pos]
cmap_θ      = cgrad(:amp, max(length(nonzero_pos), 2); categorical = true)
θ_colors    = [cmap_θ[i] for i in eachindex(nonzero_pos)]
xlims_θ     = (0.8 * minimum(θky), 1.2 * maximum(θky))
plain_number(x) = x >= 1 ? string(isinteger(x) ? Int(x) : round(x; digits = 2)) :
                           string(round(x; digits = ceil(Int, -log10(x)) + 1))
const STYLE = (guidefontsize = 10, tickfontsize = 8, framestyle = :box, grid = :none,
               legend = false, titlefontsize = 11, left_margin = 10Plots.mm,
               bottom_margin = 10Plots.mm, top_margin = 3Plots.mm, right_margin = 3Plots.mm)
const LOG_θ_GRID = (xgrid = true, xminorgrid = true, gridalpha = 0.25, minorgridalpha = 0.12)
τ_lab = L"\tau = %$(round(to_kyr(τ_alb), digits = 1))\ \mathrm{kyr}"

# a) the record: measured samples only, broken at the gaps
t_plot, x_plot = Float64[], Float64[]
for i in eachindex(x_alb)
    i > 1 && seg_alb[i] != seg_alb[i - 1] && (push!(t_plot, NaN); push!(x_plot, NaN))
    push!(t_plot, age_alb[i]); push!(x_plot, x_alb[i])
end
pa = plot(t_plot, x_plot; color = COL_ALB, lw = 0.6, xlims = extrema(age_alb),
          xlabel = "Age below top of section (Ma, $(sed_rate) cm/kyr)", ylabel = "Inclination (deg)",
          title = "a) Alberti et al. (2023), Maud Rise", STYLE...)
hline!(pa, [0.0]; color = :gray, lw = 0.6)

# b) ACF and the chosen delay
lag_kyr = to_kyr.(0:τmax_acf)
pb = plot(lag_kyr, [1.0; acf_alb]; color = COL_ALB, lw = 2, xlims = (0, maximum(lag_kyr)),
          xlabel = "Lag (kyr)", ylabel = "Autocorrelation", title = "b) Autocorrelation of |inclination|", STYLE...)
hline!(pb, [0.0]; color = :gray, lw = 0.8, ls = :dash)
vline!(pb, [to_kyr(τ_alb)]; color = :black, lw = 1.5, ls = :dash)
annotate!(pb, to_kyr(τ_alb) + 2, 0.85, text("used: " * τ_lab, 8, :left, "Computer Modern"))
annotate!(pb, to_kyr(τ_alb) + 2, 0.75, text("running mean removed: $(round(Int, acf_window_kyr)) kyr", 8, :left, "Computer Modern"))

# c) complexity vs τ: record and every θ
τk = to_kyr.(τ_sweep)
pc = plot(; xlabel = L"\tau\ (\mathrm{kyr})", ylabel = "Complexity", title = "c) Complexity vs delay", STYLE...)
for (i, k) in enumerate(nonzero_pos)
    plot!(pc, τk, results[k].sweep_C; color = θ_colors[i], lw = 1.2)
end
theta0_pos === nothing || plot!(pc, τk, results[theta0_pos].sweep_C; color = :black, lw = 1.5, ls = :dash)
plot!(pc, τk, last.(HC_alb_sweep); color = COL_ALB, lw = 3)
vline!(pc, [to_kyr(τ_alb)]; color = :black, lw = 0.8, ls = :dot)

# d) Lorenz curves at τ_alb
ranks01 = collect(0:factorial(m_op)) ./ factorial(m_op)
pd = plot(ranks01, ranks01; color = :gray, lw = 0.8, ls = :dash, xlims = (0, 1), ylims = (0, 1),
          xlabel = "Pattern rank", ylabel = "Accumulated probability", title = "d) Majorization curves, " * τ_lab, STYLE...)
for (i, k) in enumerate(nonzero_pos)
    plot!(pd, ranks01, [0.0; lorenz_curve(results[k].probs)]; color = θ_colors[i], lw = 1.5)
end
theta0_pos === nothing || plot!(pd, ranks01, [0.0; lorenz_curve(results[theta0_pos].probs)]; color = :black, lw = 2)
plot!(pd, ranks01, [0.0; lorenz_curve(code_freqs(c_alb))]; color = COL_ALB, lw = 3)

# e) entropy–complexity plane at τ_alb
c_ec = StatisticalComplexity(; o = OrdinalPatterns(; m = m_op, τ = 1))
min_raw, max_raw = entropy_complexity_curves(c_ec; num_max = 1, num_min = 1000)
curve(raw) = (o = sortperm([Float64(p[1]) for p in raw]);
              ([Float64(p[1]) for p in raw][o], [Float64(p[2]) for p in raw][o]))
pe = plot(curve(max_raw)...; color = :black, lw = 0.9, ls = :dash, xlims = (0.75, 1.0), ylims = (0.0, 0.35),
          xlabel = "Entropy", ylabel = "Complexity", title = "e) Complexity-Entropy Causality Plane, " * τ_lab, STYLE...)
plot!(pe, curve(min_raw)...; color = :black, lw = 0.9, ls = :dash)
Hθ, Cθ = [results[k].H for k in nonzero_pos], [results[k].C for k in nonzero_pos]
plot!(pe, Hθ, Cθ; color = :gray, lw = 1.5)
scatter!(pe, Hθ, Cθ; markersize = 7, markercolor = θ_colors, markerstrokewidth = 0)
theta0_pos === nothing ||
    scatter!(pe, [results[theta0_pos].H], [results[theta0_pos].C]; markersize = 7, markercolor = :black, markerstrokewidth = 0)
for q in 10.0 .^ (floor(Int, log10(minimum(θky))):ceil(Int, log10(maximum(θky))))
    i = argmin(abs.(log10.(θky) .- log10(q)))
    annotate!(pe, Hθ[i] + 0.005, Cθ[i], text("$(plain_number(θky[i])) kyr", 7, :left, "Computer Modern"))
end
HC_alb = HC_codes(c_alb, τ_alb)
scatter!(pe, [HC_alb[1]], [HC_alb[2]]; markercolor = COL_ALB, markerstrokewidth = 0, markersize = 12)

# f) p-value vs θ (shifted-logit axis centred at α)
shifted_logit(p, α = α_level) = (pc = clamp(p, 1e-4, 1 - 1e-4); log10((pc * (1 - α)) / (α * (1 - pc))))
p_ticks = [0.0001, 0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99]
y_ticks = shifted_logit.(p_ticks)
pθ      = [results[k].p for k in nonzero_pos]
pf = plot(; xscale = :log10, xlims = xlims_θ, xformatter = plain_number, minorticks = true,
          yticks = (y_ticks, string.(p_ticks)), ylims = (minimum(y_ticks) - 0.1, maximum(y_ticks)),
          xlabel = L"\theta\ (\mathrm{kyr})", ylabel = "p-value", title = "f) Majorization test vs Davis2021",
          STYLE..., LOG_θ_GRID...)
hspan!(pf, [minimum(y_ticks) - 0.1, shifted_logit(α_level)]; color = :firebrick, alpha = 0.08)
hline!(pf, [shifted_logit(α_level)]; color = :firebrick, lw = 1, alpha = 0.6)
plot!(pf, θky, shifted_logit.(pθ); color = COL_ALB, lw = 2.5)
scatter!(pf, θky, shifted_logit.(pθ); markersize = 7, markercolor = θ_colors, markerstrokewidth = 0)
theta0_pos === nothing ||
    hline!(pf, [shifted_logit(results[theta0_pos].p)]; color = :black, lw = 1.5, ls = :dash)

# legend (outside the panels)
lg = plot(; framestyle = :none, axis = false, grid = false, ticks = nothing,
          legend = :left, legendfontsize = 9, foreground_color_legend = nothing)
sw!(col, lab) = scatter!(lg, [NaN], [NaN]; markershape = :rect, markersize = 8, markercolor = col,
                         markerstrokewidth = 0, label = lab)
sw!(COL_ALB, "Alberti et al. (2023)")
sw!(θ_colors[end], "Davis2021 (colour = " * L"\theta" * ")")
sw!(:black, "Davis2021, " * L"\theta = 0")
plot!(lg, [NaN], [NaN]; color = :black, lw = 1.5, ls = :dash, label = L"\theta = 0" * " (panels c, f)")
plot!(lg, [NaN], [NaN]; color = :black, lw = 0.8, ls = :dot, label = "Chosen delay (panel c)")

main_fig = plot(plot(pa, pb, pc; layout = @layout([a{0.45w} b c])),
                plot(pd, pe, pf; layout = (1, 3)); layout = grid(2, 1))
fig = plot(main_fig, lg; layout = @layout([a{0.86w} b]), size = (2000, 1000))
savefig(fig, joinpath(fig_dir, "alberti_summary.pdf"))
println("\nFigure saved to $(joinpath(fig_dir, "alberti_summary.pdf"))")
