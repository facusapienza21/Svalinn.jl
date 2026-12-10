# One-off conversion: extracts the GPTS2012 columns (the last 4) of CK95-GPTS2012.csv into
# GPTS_2012.txt, in the same tab-separated "Start\tEnd\t<name>" format as GPTS_CK95.txt
# (normal-polarity chrons, ages in Ma). The CSV uses decimal commas inside quoted fields;
# rows where the GPTS2012 columns are blank (the two timescales' chrons don't line up
# one-to-one, so the CSV has padding rows) are skipped. Run from anywhere:
#
#   julia examples/datasets/convert_GPTS2012.jl

using Printf

src = joinpath(@__DIR__, "CK95-GPTS2012.csv")
dst = joinpath(@__DIR__, "GPTS_2012.txt")

# Split on commas that are outside double quotes.
split_csv(line) = split(line, r",(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)")
parse_num(s) = (s = strip(s, '"'); isempty(s) ? nothing : parse(Float64, replace(s, "," => ".")))

chrons = Tuple{Float64, Float64, String}[]
for line in Iterators.drop(eachline(src), 1)   # skip header
    c = split_csv(line)
    s, e = parse_num(c[6]), parse_num(c[7])
    (s === nothing || e === nothing) && continue
    push!(chrons, (s, e, String(strip(c[8]))))
end

# Sanity checks: positive durations, sorted, non-overlapping.
for (i, (s, e, name)) in enumerate(chrons)
    e > s || error("non-positive duration for $name: $(s)–$(e)")
    i > 1 && s < chrons[i - 1][2] && error("overlap/unsorted at $name")
end

open(dst, "w") do io
    println(io, "Start\tEnd\tGPTS2012")
    for (s, e, name) in chrons
        @printf(io, "%.3f\t%.3f\t%s\n", s, e, name)
    end
end
println("Wrote $(length(chrons)) chrons ($(chrons[1][1]) to $(chrons[end][2]) Ma) to $dst")
