import argparse
import json
import os
import random
import math
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap

# Lattice states
SOLVENT, WT, DEAM, MET = 0, 1, 2, 3
OUTDIR = "."
SHOW = True
STATE_NAMES = {SOLVENT: "solvent", WT: "WT", DEAM: "deamidated", MET: "Met-oxidised"}


# Config loading

def load_config(path="config_truncox.json", overrides=None):
    with open(path) as f:
        cfg = json.load(f)

    th = cfg["thermodynamics"]
    for item in (overrides or []):
        key, val = item.split("=")
        if key not in th:
            raise KeyError(f"--set: unknown thermodynamics key '{key}'")
        th[key] = float(val)
        print(f"Override: {key} = {th[key]}")

    L   = cfg["lattice_size"]
    sim = cfg["simulation"]
    trk = cfg["tracking"]
    ana = cfg["analysis"]
    out = cfg["output"]

    pairs = {
        (WT, WT):         th["E_WW"],
        (WT, DEAM):       th["E_WD"],
        (WT, MET):        th["E_WM"],
        (DEAM, DEAM):     th["E_DD"],
        (DEAM, MET):      th["E_DM"],
        (MET, MET):       th["E_MM"],
        (WT, SOLVENT):    th["E_ws"],
        (DEAM, SOLVENT):  th["E_ds"],
        (MET, SOLVENT):   th["E_ms"],
        (SOLVENT, SOLVENT): th["E_ss"],
    }
    J = {}
    for (a, b), e in pairs.items():
        J[(a, b)] = e
        J[(b, a)] = e

    # every state pair must be defined and the matrix must be symmetric
    for a in range(4):
        for b in range(4):
            assert (a, b) in J, f"missing interaction for states {a},{b}"
            assert J[(a, b)] == J[(b, a)], f"asymmetric interaction {a},{b}"

    print("Interaction matrix (rows/cols: solvent, WT, deamidated, Met-oxidised):")
    for a in range(4):
        print("  " + "  ".join(f"{J[(a, b)]:9.4f}" for b in range(4)))
    for k, v in cfg.get("provenance", {}).items():
        print(f"  {k}: {v}")

    return (L, th["kBT"], th.get("pair_energy_weight", 0.5), J, cfg.get("random_seed"),
            sim, trk, ana, out, cfg.get("ptm_label", "run"), cfg)


# Simulation
def run_simulation(occupancy, time_steps, L, kBT, w, J, sim_cfg, trk_cfg):

    f_deam = sim_cfg["ptm_fractions"]["deamidated"]
    f_met  = sim_cfg["ptm_fractions"]["met_oxidised"]
    assert f_deam + f_met <= 1.0, "PTM fractions must sum to <= 1"
    max_cluster_iv = trk_cfg["max_cluster_interval"]
    time_series_iv = trk_cfg["time_series_interval"]
    snapshot_iv    = trk_cfg["snapshot_interval"]

    # initialise lattice: WT / deamidated / Met-oxidised / solvent
    lattice = [[SOLVENT] * L for _ in range(L)]
    for i in range(L):
        for j in range(L):
            if random.random() < occupancy:
                r = random.random()
                if r < f_deam:
                    lattice[i][j] = DEAM
                elif r < f_deam + f_met:
                    lattice[i][j] = MET
                else:
                    lattice[i][j] = WT

    def neighbors(x, y):
        return [
            ((x - 1) % L, y), ((x + 1) % L, y),
            (x, (y - 1) % L), (x, (y + 1) % L),
            ((x - 1) % L, (y - 1) % L), ((x - 1) % L, (y + 1) % L),
            ((x + 1) % L, (y - 1) % L), ((x + 1) % L, (y + 1) % L),
        ]

    def site_energy(x, y):
        particle = lattice[x][y]
        return w * sum(J[(particle, lattice[nx][ny])] for nx, ny in neighbors(x, y))

    def protein_clusters():
        visited = [[False] * L for _ in range(L)]
        clusters = []
        for i in range(L):
            for j in range(L):
                if lattice[i][j] != 0 and not visited[i][j]:
                    stack = [(i, j)]
                    visited[i][j] = True
                    size = 0
                    while stack:
                        x, y = stack.pop()
                        size += 1
                        for nx, ny in neighbors(x, y):
                            if lattice[nx][ny] != 0 and not visited[nx][ny]:
                                visited[nx][ny] = True
                                stack.append((nx, ny))
                    clusters.append(size)
        return clusters

    particle_positions = [(i, j) for i in range(L) for j in range(L) if lattice[i][j] != 0]
    pos_to_idx = {pos: k for k, pos in enumerate(particle_positions)}

    # MSD tracking
    initial_positions = particle_positions.copy()
    msd_values = []
    msd_time = []

    fraction_vs_time     = []
    largest_size_vs_time = []
    time_axis            = []
    cluster_freq_vs_time = {}
    cluster_snapshots    = []
    lattice_snapshots    = []

    clusters_initial = protein_clusters()
    max_cluster      = 0
    accepted_moves   = 0
    total_moves      = 0

    for t in range(time_steps):

        if t % max_cluster_iv == 0:
            c = protein_clusters()
            if c:
                max_cluster = max(max_cluster, max(c))

        if t % time_series_iv == 0:
            clusters        = protein_clusters()
            largest_cluster = max(clusters) if clusters else 0
            total_particles = len(particle_positions)

            fraction_vs_time.append(largest_cluster / total_particles)
            largest_size_vs_time.append(largest_cluster)
            time_axis.append(t)

            freq = {}
            for size in clusters:
                freq[size] = freq.get(size, 0) + 1

            for size in freq:
                if size not in cluster_freq_vs_time:
                    cluster_freq_vs_time[size] = [0] * (len(time_axis) - 1)
            for size in cluster_freq_vs_time:
                cluster_freq_vs_time[size].append(freq.get(size, 0))

            # MSD calculation
            total_r2 = 0
            for idx_p, (x, y) in enumerate(particle_positions):
                x0, y0 = initial_positions[idx_p]
                dx = x - x0
                dy = y - y0

                # periodic boundary correction
                if dx > L / 2:
                    dx -= L
                elif dx < -L / 2:
                    dx += L
                if dy > L / 2:
                    dy -= L
                elif dy < -L / 2:
                    dy += L

                total_r2 += dx ** 2 + dy ** 2

            msd_values.append(total_r2 / len(particle_positions))
            msd_time.append(t)

        if t % snapshot_iv == 0:
            cluster_snapshots.append(protein_clusters())
            lattice_snapshots.append([row[:] for row in lattice])

        # MC move
        idx    = random.randint(0, len(particle_positions) - 1)
        x, y   = particle_positions[idx]
        nx, ny = random.choice(neighbors(x, y))
        p1, p2 = lattice[x][y], lattice[nx][ny]

        E_before = site_energy(x, y) + site_energy(nx, ny)
        lattice[x][y], lattice[nx][ny] = p2, p1
        E_after  = site_energy(x, y) + site_energy(nx, ny)

        total_moves += 1
        dE = E_after - E_before

        if dE <= 0 or random.random() < math.exp(-dE / kBT):
            accepted_moves += 1
            # keep particle bookkeeping consistent, including protein-protein swaps
            if p2 != 0:
                jdx = pos_to_idx[(nx, ny)]
                particle_positions[jdx] = (x, y)
                pos_to_idx[(x, y)] = jdx
            else:
                del pos_to_idx[(x, y)]
            particle_positions[idx] = (nx, ny)
            pos_to_idx[(nx, ny)] = idx
        else:
            lattice[x][y], lattice[nx][ny] = p1, p2

    clusters_final = protein_clusters()

    avg_r = math.sqrt(msd_values[-1]) if msd_values else 0

    print(f"  Acceptance rate: {accepted_moves / total_moves:.4f}")
    print(f"  Final MSD: {msd_values[-1]:.3f}")
    print(f"  Average displacement r = {avg_r:.3f} lattice units")

    return (fraction_vs_time, largest_size_vs_time, time_axis,
            clusters_initial, clusters_final,
            cluster_freq_vs_time, max_cluster,
            cluster_snapshots, lattice_snapshots)


# Run all simulations

def run_all(L, kBT, w, J, sim_cfg, trk_cfg):
    occupancies     = sim_cfg["occupancies"]
    time_steps_list = sim_cfg["time_steps_list"]

    cluster_results         = {}
    time_series_results     = {}
    largest_size_results    = {}
    cluster_freq_results    = {}
    max_cluster_results     = {}
    cluster_snapshots_store = {}
    lattice_snapshots_store = {}

    for occ in occupancies:
        for steps in time_steps_list:
            print(f"Running: occ={occ}, steps={steps}")
            (fc, lc_size, time_axis,
             clusters_i, clusters_f,
             cluster_freq, max_cluster_size,
             cluster_snaps, lattice_snaps) = run_simulation(occ, steps, L, kBT, w, J, sim_cfg, trk_cfg)

            print(f"  Max cluster ever observed: {max_cluster_size}")

            cluster_snapshots_store[(occ, steps)] = cluster_snaps
            lattice_snapshots_store[(occ, steps)] = lattice_snaps
            time_series_results[(occ, steps)]     = (time_axis, fc)
            largest_size_results[(occ, steps)]    = (time_axis, lc_size)
            cluster_results[(occ, steps)]         = (clusters_i, clusters_f)
            cluster_freq_results[(occ, steps)]    = (time_axis, cluster_freq)
            max_cluster_results[(occ, steps)]     = max_cluster_size

    return (cluster_results, time_series_results, largest_size_results,
            cluster_freq_results, max_cluster_results,
            cluster_snapshots_store, lattice_snapshots_store)


def _subplot_grid(occupancies, time_steps_list, figsize):
    return plt.subplots(len(occupancies), len(time_steps_list), figsize=figsize, squeeze=False)


def binned_series(time_axis, cluster_freq, lo, hi):
    result = []
    for t_idx in range(len(time_axis)):
        total           = sum(sz * cluster_freq[sz][t_idx] for sz in cluster_freq if lo <= sz <= hi)
        total_particles = sum(sz * cluster_freq[sz][t_idx] for sz in cluster_freq)
        result.append(total / total_particles if total_particles > 0 else 0)
    return result


def _finish(fig, name):
    """Save the figure into the results folder, optionally show it, then close it."""
    fig.savefig(os.path.join(OUTDIR, name), dpi=150)
    print(f"Saved: {os.path.join(OUTDIR, name)}")
    if SHOW:
        plt.show()
    plt.close(fig)


# Plot functions

def plot_cluster_histograms(occupancies, time_steps_list, cluster_results):
    fig, axes = _subplot_grid(occupancies, time_steps_list, (10, 6))
    for i, occ in enumerate(occupancies):
        for j, steps in enumerate(time_steps_list):
            clusters_i, clusters_f = cluster_results[(occ, steps)]
            ax = axes[i][j]
            ax.hist(clusters_i, bins=20, alpha=0.5, label="Initial")
            ax.hist(clusters_f, bins=20, alpha=0.7, label="Final")
            ax.set_yscale("log")
            ax.set_title(f"occ={occ}, steps={steps}")
            ax.set_xlabel("Cluster size")
            ax.set_ylabel("Frequency (log scale)")
            ax.legend()
    plt.tight_layout()
    _finish(fig, "cluster_histograms.png")


def plot_largest_cluster_fraction(occupancies, time_steps_list, time_series_results):
    fig, axes = _subplot_grid(occupancies, time_steps_list, (10, 6))
    for i, occ in enumerate(occupancies):
        for j, steps in enumerate(time_steps_list):
            time_axis, fc = time_series_results[(occ, steps)]
            ax = axes[i][j]
            ax.plot(time_axis, fc)
            ax.set_title(f"occ={occ}, steps={steps}")
            ax.set_xlabel("Simulation steps")
            ax.set_ylabel("Largest cluster fraction")
    plt.tight_layout()
    _finish(fig, "largest_cluster_fraction.png")


def plot_binned_distribution(occupancies, time_steps_list, cluster_freq_results, ana_cfg):
    bins = [tuple(b) for b in ana_cfg["cluster_bins"]]
    fig, axes = _subplot_grid(occupancies, time_steps_list, (12, 8))
    for i, occ in enumerate(occupancies):
        for j, steps in enumerate(time_steps_list):
            time_axis, cluster_freq = cluster_freq_results[(occ, steps)]
            ax = axes[i][j]
            for lo, hi in bins:
                ax.plot(time_axis, binned_series(time_axis, cluster_freq, lo, hi), label=f"{lo}-{hi}")
            ax.set_title(f"occ={occ}, steps={steps}")
            ax.set_xlabel("Simulation steps")
            ax.set_ylabel("Fraction of particles in size range")
            ax.legend(fontsize=6)
    plt.tight_layout()
    _finish(fig, "binned_distribution.png")


def plot_largest_fraction_with_overlay(occupancies, time_steps_list,
                                       time_series_results, cluster_freq_results, ana_cfg):
    lo, hi = ana_cfg["largest_cluster_overlay_bin"]
    fig, axes = _subplot_grid(occupancies, time_steps_list, (10, 6))
    for i, occ in enumerate(occupancies):
        for j, steps in enumerate(time_steps_list):
            time_axis, fc   = time_series_results[(occ, steps)]
            _, cluster_freq = cluster_freq_results[(occ, steps)]
            ax = axes[i][j]
            ax.plot(time_axis, fc, label="Largest cluster fraction")
            ax.plot(time_axis, binned_series(time_axis, cluster_freq, lo, hi),
                    linestyle="--", label=f"{lo}-{hi} bin")
            ax.set_title(f"occ={occ}, steps={steps}")
            ax.set_xlabel("Simulation steps")
            ax.set_ylabel("Fraction")
            ax.legend()
    plt.tight_layout()
    _finish(fig, "largest_fraction_overlay.png")


def plot_absolute_largest_cluster(occupancies, time_steps_list, largest_size_results, L, ana_cfg):
    ylim   = ana_cfg["largest_cluster_ylim"]
    yticks = ana_cfg["largest_cluster_yticks"]
    fig, axes = _subplot_grid(occupancies, time_steps_list, (10, 6))
    for i, occ in enumerate(occupancies):
        for j, steps in enumerate(time_steps_list):
            time_axis, lc_size = largest_size_results[(occ, steps)]
            total_particles    = int(occ * L * L)
            ax = axes[i][j]
            ax.plot(time_axis, lc_size, color="magenta", linewidth=1.2, alpha=0.85,
                    label=f"Largest cluster (occ={occ})")
            ax.fill_between(time_axis, lc_size, alpha=0.12, color="magenta")
            ax.axhline(total_particles, color="grey", linewidth=0.8, linestyle=":",
                       label=f"Total proteins (~{total_particles})")
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            ax.set_title(f"occ={occ}, steps={steps}", fontsize=10)
            ax.set_xlabel("Simulation steps")
            ax.set_ylabel("Largest cluster size (# proteins)")
            ax.legend(fontsize=7)
    fig.suptitle("Largest Cluster Size vs Time", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _finish(fig, "absolute_largest_cluster.png")


def plot_last_two_bins(occupancies, time_steps_list, cluster_freq_results, ana_cfg):
    bins       = [tuple(b) for b in ana_cfg["last_two_bins"]]
    colors_map = {tuple(b): c for b, c in zip(bins, ["green", "red"])}
    fig, axes  = _subplot_grid(occupancies, time_steps_list, (10, 6))
    for i, occ in enumerate(occupancies):
        for j, steps in enumerate(time_steps_list):
            time_axis, cluster_freq = cluster_freq_results[(occ, steps)]
            ax = axes[i][j]
            for lo, hi in bins:
                ax.plot(time_axis, binned_series(time_axis, cluster_freq, lo, hi),
                        linewidth=2, color=colors_map[(lo, hi)], label=f"{lo}-{hi}")
            ax.set_title(f"occ={occ}, steps={steps}")
            ax.set_xlabel("Simulation steps")
            ax.set_ylabel("Fraction of particles")
            ax.legend()
    plt.tight_layout()
    _finish(fig, "last_two_bins.png")


# Animation functions

def save_cluster_growth_gif(cluster_snapshots_store, ana_cfg, out_cfg):
    occ   = ana_cfg["animation_occupancy"]
    steps = ana_cfg["animation_time_steps"]
    rng   = ana_cfg["hist_animation_range"]
    bins  = ana_cfg["hist_animation_bins"]
    ylim  = ana_cfg["hist_animation_ylim"]
    snaps = cluster_snapshots_store[(occ, steps)]

    fig, ax = plt.subplots()

    def update(frame):
        ax.clear()
        ax.hist(snaps[frame], bins=bins, range=rng, color="blue", alpha=0.7)
        ax.set_xlim(0, rng[1])
        ax.set_ylim(0, ylim)
        ax.set_title(f"Cluster Growth Over Time (frame {frame})")
        ax.set_xlabel("Cluster size (# proteins)")
        ax.set_ylabel("Frequency")

    ani = animation.FuncAnimation(fig, update, frames=len(snaps),
                                  interval=out_cfg["animation_interval_ms"])
    path = os.path.join(OUTDIR, out_cfg["cluster_growth_gif"])
    ani.save(path, writer="pillow")
    plt.close()
    print(f"Saved: {path}")


def save_lattice_evolution_gif(lattice_snapshots_store, ana_cfg, out_cfg, L):
    occ   = ana_cfg["animation_occupancy"]
    steps = ana_cfg["animation_time_steps"]
    snaps = lattice_snapshots_store[(occ, steps)]
    cmap  = ListedColormap(["white", "blue", "red", "green"])

    fig, ax = plt.subplots()

    def update(frame):
        ax.clear()
        ax.imshow(snaps[frame], cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
        ax.set_xticks(range(0, L, 20))
        ax.set_yticks(range(0, L, 20))
        ax.grid(color="gray", linestyle="-", linewidth=0.3)
        ax.set_title(f"Lattice Evolution (frame {frame})")
        ax.set_xlabel("X (lattice sites)")
        ax.set_ylabel("Y (lattice sites)")
        ax.legend(handles=[
            Patch(facecolor="blue",  label="WT"),
            Patch(facecolor="red",   label="Deamidated"),
            Patch(facecolor="green", label="Met-oxidised"),
            Patch(facecolor="white", edgecolor="black", label="Solvent"),
        ], loc="upper right", fontsize=8)

    ani = animation.FuncAnimation(fig, update, frames=len(snaps),
                                  interval=out_cfg["animation_interval_ms"])
    path = os.path.join(OUTDIR, out_cfg["lattice_evolution_gif"])
    ani.save(path, writer="pillow")
    plt.close()
    print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_deamidoxid.json")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a thermodynamics value, e.g. --set E_DM=-2.0")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--label", default=None,
                        help="PTM label for the results folder (default: ptm_label in config)")
    parser.add_argument("--no-show", action="store_true", help="save figures without opening windows")
    args = parser.parse_args()

    global OUTDIR, SHOW
    (L, kBT, w, J, cfg_seed, sim_cfg, trk_cfg,
     ana_cfg, out_cfg, label, cfg) = load_config(args.config, args.set)

    label = args.label or label
    OUTDIR = f"results_{label}"
    os.makedirs(OUTDIR, exist_ok=True)
    SHOW = not args.no_show
    print(f"Results folder: {OUTDIR}")
    with open(os.path.join(OUTDIR, "config_used.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    seed = args.seed if args.seed is not None else cfg_seed
    if seed is not None:
        random.seed(seed)
        print(f"Random seed: {seed}")

    occupancies     = sim_cfg["occupancies"]
    time_steps_list = sim_cfg["time_steps_list"]

    (cluster_results, time_series_results, largest_size_results,
     cluster_freq_results, max_cluster_results,
     cluster_snapshots_store, lattice_snapshots_store) = run_all(L, kBT, w, J, sim_cfg, trk_cfg)

    plot_cluster_histograms(occupancies, time_steps_list, cluster_results)
    save_cluster_growth_gif(cluster_snapshots_store, ana_cfg, out_cfg)
    plot_largest_cluster_fraction(occupancies, time_steps_list, time_series_results)
    plot_binned_distribution(occupancies, time_steps_list, cluster_freq_results, ana_cfg)
    plot_largest_fraction_with_overlay(occupancies, time_steps_list,
                                       time_series_results, cluster_freq_results, ana_cfg)
    plot_absolute_largest_cluster(occupancies, time_steps_list, largest_size_results, L, ana_cfg)
    plot_last_two_bins(occupancies, time_steps_list, cluster_freq_results, ana_cfg)
    save_lattice_evolution_gif(lattice_snapshots_store, ana_cfg, out_cfg, L)

    summary = {f"occ={o}, steps={t}": {"max_cluster_observed": m}
               for (o, t), m in max_cluster_results.items()}
    with open(os.path.join(OUTDIR, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
