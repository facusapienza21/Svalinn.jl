# Run every analysis for the model of this folder and produce all figures, the same set as
# for Davis2021 in examples/tests/:
#
#   julia --project=examples examples/tests/other_models/Logistic_p1.5/run_all.jl
#
# Each script runs in its own Julia process (with all threads and a headless plotting
# backend), so their global variables cannot interfere. The σ(θ) calibration is the
# expensive step and is skipped when data/sigma_calibration.txt already exists; set
# RECALIBRATE=true to redo it:
#
#   RECALIBRATE=true julia --project=examples examples/tests/other_models/Logistic_p1.5/run_all.jl
#
# Outputs (all in this folder):
#   data/sigma_calibration.txt, figures/sigma_calibration.pdf           calibration
#   1_chron_length/figures/test1_figure.pdf                            Test 1
#   2_asymmetry/figures/                                               Test 2
#   3_ordinal_pattern/figures/                                         Test 3
#   figures/<MODEL>_trajectories_seed<seed>.pdf                        trajectories

project  = normpath(joinpath(@__DIR__, "..", "..", ".."))   # examples/
nthreads = get(ENV, "JULIA_NUM_THREADS", string(Sys.CPU_THREADS))
recalibrate = lowercase(get(ENV, "RECALIBRATE", "false")) == "true"
calib_file  = joinpath(@__DIR__, "data", "sigma_calibration.txt")

scripts = String[]
if recalibrate || !isfile(calib_file)
    push!(scripts, "calibrate_sigma_theta.jl")
else
    println("Using existing calibration $calib_file (set RECALIBRATE=true to redo it)")
end
append!(scripts, ["Explore.jl",
                  "1_chron_length/main_run.jl",
                  "1_chron_length/main_plot.jl",
                  "2_asymmetry/main.jl",
                  "3_ordinal_pattern/main.jl"])

timings = Pair{String, Float64}[]
for s in scripts
    file = joinpath(@__DIR__, s)
    println("\n", "="^88, "\nRunning $s ($nthreads threads)\n", "="^88)
    cmd = addenv(`$(Base.julia_cmd()) -t $nthreads --project=$project $file`,
                 "GKSwstype" => "nul")
    t = @elapsed run(cmd)
    push!(timings, s => t)
end

println("\n", "="^88, "\nDone. Timings:")
for (s, t) in timings
    println("  ", rpad(s, 32), round(t / 60, digits = 1), " min")
end
