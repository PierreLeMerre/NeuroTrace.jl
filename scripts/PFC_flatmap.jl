# ============================================================================
#  PFC_flatmap.jl  —  Units projected onto the 2D prefrontal-cortex flatmap
#
#  Every unit is placed at its main electrode's Allen CCF position — after a
#  per-probe alignment so that each unit's NWB region label matches the Allen
#  annotation of its voxel (see the "Align" cell) — then
#  looked up in the PFC flatmap volumes (anno_U_filled / anno_V_filled.nrrd,
#  from Allen_CCF_Julia) which assign each PFC voxel a (U, V) flatmap
#  coordinate.  anno_PFC.nrrd restricts this to the 11 PFC areas (the
#  *_filled volumes also hold values outside PFC).  Units are drawn over the
#  region outlines of flatmap_PFC_template.svg.
#
#  The flatmap volumes cover one hemisphere only; units from the other
#  hemisphere are mirrored onto it.  Units outside the PFC areas are not
#  shown.
#
#  Data path, unit filters, region list and colours come from config.toml;
#  the flatmap file location is `flatmap_path` in config.toml.
#
#  Run cell-by-cell in VSCode (Shift+Enter), whole file (Ctrl+F5), or
#      julia --project=. scripts/PFC_flatmap.jl
# ============================================================================

# %% ── Configuration (edit before running) ──────────────────────────────────

COLOR_BY    = :region   # :region or :session
DISTINCT    = true      # true: distinct palette (Allen PFC colours are all
                        # similar greens); false: Allen colours.
                        # `region_colors` in config.toml overrides both.
MARKER_SIZE = 3
SHOW_LABELS = true      # draw area names from the SVG template
SNAP_RADIUS = 50        # max distance (10 µm voxels) a unit may be moved to
                        # reach its labelled area after per-probe alignment

# PFC areas (legend order).  `regions` in config.toml can restrict which are shown.
PFC_AREAS = ["MOs", "FRP", "ACAd", "ACAv", "PL", "ILA",
             "ORBl", "ORBm", "ORBvl", "AId", "AIv"]

# %% ── Dependencies ──────────────────────────────────────────────────────────

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

using Plots
using Statistics
using TOML
import FileIO, NRRD     # FileIO.load stays qualified (no clash with IO.load)
gr()

using HDF5
using NeuroTrace
using NeuroTrace.IO: load_config, load_units, unit_keep_masks, descendants,
                     load_atlas, region_color_map

# %% ── Load config and flatmap files ──────────────────────────────────────────

cfg_path = joinpath(@__DIR__, "config.toml")
cfg      = load_config(cfg_path)
atlas    = load_atlas()
cfg_raw  = TOML.parsefile(cfg_path)

flatmap_dir = expanduser(get(cfg_raw, "flatmap_path",
                             joinpath(homedir(), "Documents", "Julia",
                                      "Allen_CCF_Julia", "utils")))
A_FILE   = joinpath(flatmap_dir, "anno_PFC.nrrd")
U_FILE   = joinpath(flatmap_dir, "anno_U_filled.nrrd")
V_FILE   = joinpath(flatmap_dir, "anno_V_filled.nrrd")
SVG_FILE = joinpath(flatmap_dir, "flatmap_PFC_template.svg")
for f in (A_FILE, U_FILE, V_FILE, SVG_FILE)
    isfile(f) || error("Flatmap file not found: $f\n" *
                       "Set `flatmap_path` in config.toml to the folder holding " *
                       "anno_PFC.nrrd, anno_U_filled.nrrd, anno_V_filled.nrrd and flatmap_PFC_template.svg")
end

_save(fig, stem) = isempty(cfg.save_path) ? nothing :
    (mkpath(cfg.save_path);
     out = joinpath(cfg.save_path, "$(stem).$(cfg.save_format)");
     savefig(fig, out); println("Saved: $out"))

# %% ── Electrodes, units and their CCF positions ─────────────────────────────

const VOL_SIZE = (1320, 800, 1140)   # 10 µm CCF volume: AP × DV × ML
const ML_MID   = 570                 # midline voxel

# Allen structure ids used in anno_PFC.nrrd
const PFC_IDS = Dict("MOs" => 993, "FRP" => 184, "ACAd" => 39, "ACAv" => 48,
                     "PL" => 972, "ILA" => 44, "ORBl" => 723, "ORBm" => 731,
                     "ORBvl" => 746, "AId" => 104, "AIv" => 119)

# NWB label ("MOs5", "ORBl2/3", …) → PFC area acronym, or "" if not PFC
const PFC_LEAF = Dict(leaf => p for p in keys(PFC_IDS) for leaf in descendants(atlas, p))
pfc_area(label) = get(PFC_LEAF, label, "")

# CCF µm → fractional voxel (i, j, k), mirrored onto the flatmap hemisphere
to_vox(x, y, z) = (x / 10, y / 10, ML_MID - abs(z / 10 - ML_MID))
inside(i, j, k) = 1 <= i <= VOL_SIZE[1] && 1 <= j <= VOL_SIZE[2] && 1 <= k <= VOL_SIZE[3]

# Per session: electrode positions/labels/probe + each unit's main electrode.
files    = NeuroTrace.IO._nwb_files(cfg.data_path)          # same order as load_units
sessions_raw = map(files) do f
    h5open(f, "r") do fid
        grp = fid["general/extracellular_ephys/electrodes"]
        xyz = NeuroTrace.IO._electrode_ccf_um(grp, f)
        n   = length(read(grp["location"]))
        (xyz    = isnothing(xyz) ? fill(NaN, n, 3) : xyz,
         labels = String.(read(grp["location"])),
         probe  = haskey(grp, "group_name") ? String.(read(grp["group_name"])) : fill("probe0", n),
         main   = Int.(read(fid["units/electrodes"])) .+ 1)
    end
end

units = load_units(cfg.data_path)
masks = unit_keep_masks(units, cfg, atlas)        # firing-rate + region filters
println("Units after filters: $(sum(sum.(masks)))")

# %% ── Align each probe to its own region labels ──────────────────────────────
# The stored AP/DV/ML are not exact CCF positions (e.g. Musall: DV is distance
# along the shank, in an unregistered brain), so the Allen annotation at those
# voxels often disagrees with the NWB region label.  For every probe we fit
#     i = i0 + dAP,   k = k0 + dML,   j = jtop + dDV + scale · (j0 − jtop)
# (jtop = shallowest site) maximising the number of PFC-labelled sites whose
# voxel carries the same Allen area.  Remaining mismatches are then snapped
# to the nearest voxel of their labelled area (≤ SNAP_RADIUS voxels).

println("Reading $(basename(A_FILE)) …")
anno = collect(FileIO.load(A_FILE))::Array{UInt16,3}

function fit_score(V, ids, jtop, dAP, dML, dDV, sc)
    m = 0
    @inbounds for q in eachindex(ids)
        i0, j0, k0 = V[q]
        i = round(Int, i0 + dAP) + 1; k = round(Int, k0 + dML) + 1
        j = round(Int, jtop + dDV + sc * (j0 - jtop)) + 1
        inside(i, j, k) && (m += anno[i, j, k] == ids[q])
    end
    m
end

function fit_probe(V, ids)
    jtop = minimum(v[2] for v in V)
    best = (-1, 0.0, 0.0, 0.0, 1.0)
    search(r1, r2, r3, r4) = for dAP in r1, dML in r2, dDV in r3, sc in r4
        m = fit_score(V, ids, jtop, dAP, dML, dDV, sc)
        m > best[1] && (best = (m, dAP, dML, dDV, sc))
    end
    search(-80:10:80, -40:20:40, -60:10:160, 0.3:0.1:1.3)               # coarse
    _, a, b, c, d = best
    search(a-8:2:a+8, b-16:4:b+16, c-8:2:c+8, max(0.2, d-0.08):0.02:d+0.08)  # fine
    return best, jtop
end

function nearest_voxel(i, j, k, id, R)
    inside(i, j, k) && anno[i, j, k] == id && return (i, j, k)
    for r in 1:R                       # expanding cubic shells
        best = nothing; bd = typemax(Int)
        for di in -r:r, dj in -r:r, dk in -r:r
            max(abs(di), abs(dj), abs(dk)) == r || continue
            ii, jj, kk = i + di, j + dj, k + dk
            inside(ii, jj, kk) && anno[ii, jj, kk] == id || continue
            d = di^2 + dj^2 + dk^2
            d < bd && (bd = d; best = (ii, jj, kk))
        end
        isnothing(best) || return best
    end
    return nothing
end

function place_units(sessions_raw, units, masks)
vox = NTuple{3,Int}[]; regions = String[]; sessions = String[]
n_direct = n_snapped = n_lost = 0
for (S, ui, m) in zip(sessions_raw, units, masks)
    for pid in unique(S.probe)
        el  = findall(e -> S.probe[e] == pid && all(isfinite, S.xyz[e, :]), eachindex(S.probe))
        pel = filter(e -> pfc_area(S.labels[e]) != "", el)
        length(pel) < 10 && continue                           # no PFC on this probe
        V   = [to_vox(S.xyz[e, :]...) for e in pel]
        ids = [PFC_IDS[pfc_area(S.labels[e])] for e in pel]
        (mt, dAP, dML, dDV, sc), jtop = fit_probe(V, ids)
        println("  $(ui.session_id) $pid: $(mt)/$(length(pel)) sites match after fit " *
                "(dAP=$dAP dML=$dML dDV=$dDV scale=$(round(sc, digits=2)))")

        for u in findall(m)
            e = S.main[u]
            (S.probe[e] == pid && all(isfinite, S.xyz[e, :])) || continue
            area = pfc_area(S.labels[e]); isempty(area) && continue
            i0, j0, k0 = to_vox(S.xyz[e, :]...)
            i = round(Int, i0 + dAP) + 1; k = round(Int, k0 + dML) + 1
            j = round(Int, jtop + dDV + sc * (j0 - jtop)) + 1
            v = nearest_voxel(i, j, k, PFC_IDS[area], SNAP_RADIUS)
            if isnothing(v)
                n_lost += 1; continue
            end
            v == (i, j, k) ? (n_direct += 1) : (n_snapped += 1)
            push!(vox, v); push!(regions, area); push!(sessions, ui.session_id)
        end
    end
end
println("PFC units placed: $(length(vox))  (matched after fit: $n_direct, " *
        "snapped to their area: $n_snapped, dropped >$(SNAP_RADIUS) vox away: $n_lost)")
return vox, regions, sessions
end

vox, regions, sessions = place_units(sessions_raw, units, masks)

anno = nothing; GC.gc()

# %% ── Flatmap (U, V) of each unit ──────────────────────────────────────────────

# Read one 2.4 GB volume, sample it at the voxels, and free it again.
function sample_volume(file, vox)
    println("Reading $(basename(file)) …")
    vol = FileIO.load(file)
    vals = [Float64(vol[v...]) for v in vox]
    vol = nothing; GC.gc()
    return vals
end

U = sample_volume(U_FILE, vox)
V = sample_volume(V_FILE, vox)

on_map = (U .> 0) .& (V .> 0)
println("Units on the PFC flatmap: $(sum(on_map)) / $(length(on_map))")

# %% ── Flatmap template (SVG outlines + area labels) ──────────────────────────

function read_flatmap_svg(path)
    svg = read(path, String)
    polys = map(eachmatch(r"<polygon[^>]*?points=\"([^\"]*)\""s, svg)) do m
        pts = [parse.(Float64, split(p, ",")) for p in split(m[1]) if !isempty(p)]
        push!(pts, pts[1])                                   # close contour
        (first.(pts), last.(pts))
    end
    labels = map(eachmatch(r"<text[^>]*?transform=\"matrix\(([^)]*)\)\"[^>]*>([^<]*)</text>"s, svg)) do m
        a, b, _, _, e, f = parse.(Float64, split(m[1]))
        (x = e, y = f, text = strip(m[2]), rot = -atand(b, a))
    end
    return polys, labels
end

polys, labels = read_flatmap_svg(SVG_FILE)

# %% ── Plot ────────────────────────────────────────────────────────────────────

disp = regions                                # PFC area of each placed unit

allx = reduce(vcat, first.(polys)); ally = reduce(vcat, last.(polys))
pad  = 40
fig  = plot(; legend = :outerright, aspect_ratio = :equal, yflip = true,
            xlims = (minimum(allx) - pad, maximum(allx) + pad),
            ylims = (minimum(ally) - pad, maximum(ally) + pad),
            axis = false, grid = false, size = (1100, 800),
            title = "PFC flatmap — $(sum(on_map)) units")

for (px, py) in polys
    plot!(fig, px, py; color = :black, linewidth = 1, label = "")
end
if SHOW_LABELS
    for l in labels
        annotate!(fig, l.x, l.y, text(l.text, 9, :grey40, :left, :bottom; rotation = l.rot))
    end
end

# Categorical colours (no grey).
const REGION_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                        "#8c564b", "#e377c2", "#bcbd22", "#17becf", "#393b79",
                        "#e7ba52", "#843c39"]
distinct(keys) = Dict{String,Any}(k => REGION_PALETTE[mod1(i, length(REGION_PALETTE))]
                                  for (i, k) in enumerate(keys))

groups, colors = if COLOR_BY == :session
    sessions = replace.(sessions, r"\.nwb$" => "")
    g = sort(unique(sessions[on_map]))
    sessions, Dict{String,Any}(zip(g, palette(:glasbey_category10_n256)[1:length(g)]))
else
    g = [p for p in PFC_AREAS if p in disp[on_map]]
    cmap = (DISTINCT && isempty(cfg.region_colors)) ? distinct(g) :
           Dict{String,Any}(region_color_map(atlas, g; custom_colors = cfg.region_colors))
    disp, cmap
end

order = COLOR_BY == :region ? [p for p in PFC_AREAS if haskey(colors, p)] :
                               sort(collect(keys(colors)))
for g in filter(g -> any(on_map .& (groups .== g)), order)
    sel = on_map .& (groups .== g)
    scatter!(fig, U[sel], V[sel]; color = colors[g], markersize = MARKER_SIZE,
             markerstrokewidth = 0, label = "$g ($(sum(sel)))")
end

display(fig)
_save(fig, "PFC_flatmap")

# Keep the window open when run from the terminal.
if !isinteractive()
    println("Press Enter to close the figure.")
    readline()
end
