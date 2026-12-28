"""Make a FastChem chemistry grid in T, p, [M/H] and C/O, written to npz files."""
import pyfastchem
import numpy as np
import os
import matplotlib.pyplot as plt
from astropy import constants as const
import shutil
import zarr
from zarr.storage import ZipStore


def round_in_log(x):
    log_floor = np.floor(np.log10(x))
    pre_exponent = np.round(x * 10 ** -log_floor, 1)
    return pre_exponent * 10 ** log_floor


def safe_log10(arr, floor=1e-300):
    """log10 of positive values, NaN stays NaN."""
    x = np.asarray(arr, dtype=float)
    out = np.full_like(x, np.nan, dtype=float)
    finite = np.isfinite(x)
    out[finite] = np.log10(np.maximum(x[finite], floor))
    return out


def load_tp_grid_from_opacity(path):
    """T [K] and p [bar] of an opacity table (.zarr, .zarr.zip or .npz)."""
    path = os.path.expanduser(path)

    # npz
    if path.endswith(".npz"):
        data = np.load(path)
        T = np.asarray(data["temperature"], dtype=float)
        p = np.asarray(data["pressure"], dtype=float)
        return T, p

    # zarr
    if path.endswith(".zarr.zip"):
        with ZipStore(path, mode="r") as store:
            root = zarr.open_group(store=store, mode="r")
            T = np.asarray(root["temperature"][:], dtype=float)
            p = np.asarray(root["pressure"][:], dtype=float)
            return T, p

    root = zarr.open_group(path, mode="r")
    T = np.asarray(root["temperature"][:], dtype=float)
    p = np.asarray(root["pressure"][:], dtype=float)
    return T, p


def modify_abundances(input_file, output_file, M_H, C_O_ratio):
    """Write an abundance file for a metallicity and C/O ratio.

    Parameters
    ----------
    input_file : str
        Solar abundance file.
    output_file : str
        New abundance file.
    M_H : float
        Metallicity [M/H].
    C_O_ratio : float
        C/O ratio.
    """
    with open(input_file, 'r') as f:
        lines = f.readlines()

    # Find the oxygen abundance
    O_abundance_base = None
    for line in lines:
        if line.startswith('#') or line.strip() == '':
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0] == 'O':
            O_abundance_base = float(parts[1])
            break

    if O_abundance_base is None:
        raise ValueError("Oxygen abundance not found in input file!")

    O_abundance_new = O_abundance_base + M_H

    # Change the other abundances
    modified_lines = []

    for line in lines:
        # Comments and empty lines
        if line.startswith('#') or line.strip() == '':
            modified_lines.append(line)
            continue

        parts = line.split()
        if len(parts) < 2:
            modified_lines.append(line)
            continue

        element = parts[0]
        abundance = float(parts[1])

        # H, He and electrons stay the same
        if element in ['H', 'He', 'e-']:
            modified_lines.append(line)
            continue

        new_abundance = abundance + M_H

            # C from the C/O ratio, log C = log(C/O) + log O
        if element == 'C':
            C_abundance = np.log10(C_O_ratio) + O_abundance_new
            modified_lines.append(f"{element}  {C_abundance:.8f}\n")
        else:
            modified_lines.append(f"{element}  {new_abundance:.8f}\n")

    with open(output_file, 'w') as f:
        f.writelines(modified_lines)

    return output_file

# T-p grid, 30 x 30 log spaced points (T rounded to 10 K, p to 2 significant figures)
T = np.round(np.logspace(2, np.log10(6000), 30), -1)  # [K]
p = round_in_log(np.logspace(-8, 3, 30))  # [bar]
# Or use the T-p grid of an opacity table
# T, p = load_tp_grid_from_opacity('../opac_data/ck/H2O_ck_R1000.zarr.zip')

# [M/H] and C/O grid
log_M_H = np.linspace(-2, 3, 15)
log_C_O = np.linspace(-1, 0.3, 15)
M_H_grid = log_M_H
C_O_grid = 10.0**log_C_O

print(f"Temperature grid: {len(T)} points")
print(f"Pressure grid: {len(p)} points")
print(f"log_M_H grid: {log_M_H}")
print(f"log_C_O grid: {log_C_O}")
print(f"Metallicity grid: {len(M_H_grid)} points, [M/H] = {M_H_grid}")
print(f"C/O ratio grid: {len(C_O_grid)} points, C/O = {C_O_grid}")
print(f"Total grid points: {len(T)} x {len(p)} x {len(M_H_grid)} x {len(C_O_grid)} = {len(T) * len(p) * len(M_H_grid) * len(C_O_grid)}")

# FastChem output folder
output_dir = './'
temp_dir = './temp_abundances/'
os.makedirs(output_dir, exist_ok=True)
os.makedirs(temp_dir, exist_ok=True)

# Species in the grid
plot_species = ['H2O1', 'C1O2', 'C1O1', 'C1H4', 'H3N1']
plot_species_labels = ['H2O', 'CO2', 'CO', 'CH4', 'NH3']

# FastChem input data, from a FastChem checkout (or FASTCHEM_INPUT_DIR)
fastchem_input_dir = os.path.expanduser(os.environ.get('FASTCHEM_INPUT_DIR', '~/FastChem/input'))
base_abundance_file = os.path.join(fastchem_input_dir, 'element_abundances', 'asplund_2021.dat')
logK_file = os.path.join(fastchem_input_dir, 'logK', 'logK.dat')

n_T = len(T)
n_p = len(p)
n_MH = len(M_H_grid)
n_CO = len(C_O_grid)

# Results (T, p, M/H, C/O, species), the number of species is known after FastChem is set up
n_species = None

print("\nInitializing FastChem to get species count...")
temp_abund = temp_dir + 'temp_init.dat'
modify_abundances(base_abundance_file, temp_abund, 0.0, 0.55)
fastchem_init = pyfastchem.FastChem(temp_abund, logK_file, 1)
n_species = fastchem_init.getGasSpeciesNumber()
species_names = [fastchem_init.getGasSpeciesSymbol(i) for i in range(n_species)]
print(f"Number of gas species: {n_species}")

mixing_ratios_5d = np.zeros((n_T, n_p, n_MH, n_CO, n_species))
mean_molecular_weight_5d = np.zeros((n_T, n_p, n_MH, n_CO))
success_flags_5d = np.zeros((n_T, n_p, n_MH, n_CO), dtype=bool)

total_iterations = n_MH * n_CO * n_T * n_p
current_iteration = 0
n_success_total = 0
n_failed_total = 0

print("\nComputing FastChem grid over T, P, [M/H], and C/O...")
print("="*70)

for i_mh, M_H in enumerate(M_H_grid):
    for i_co, C_O in enumerate(C_O_grid):
        # Abundance file
        abund_file = temp_dir + f'abundances_MH{M_H:.2f}_CO{C_O:.3f}.dat'
        modify_abundances(base_abundance_file, abund_file, M_H, C_O)

        fastchem = pyfastchem.FastChem(abund_file, logK_file, 1)
        input_data = pyfastchem.FastChemInput()
        output_data = pyfastchem.FastChemOutput()

        print(f"\n[M/H]={M_H:+.2f}, C/O={C_O:.3f} ({i_mh+1}/{n_MH}, {i_co+1}/{n_CO})")

        for i_t in range(n_T):
            for i_p in range(n_p):
                input_data.temperature = np.array([T[i_t]])
                input_data.pressure = np.array([p[i_p]])

                fastchem_flag = fastchem.calcDensities(input_data, output_data)

                if fastchem_flag == pyfastchem.FASTCHEM_SUCCESS:
                    # Number densities to mixing ratios
                    gas_number_density = p[i_p] * 1e6 / (const.k_B.cgs.value * T[i_t])
                    mixing_ratios_5d[i_t, i_p, i_mh, i_co, :] = np.array(output_data.number_densities[0]) / gas_number_density
                    mean_molecular_weight_5d[i_t, i_p, i_mh, i_co] = output_data.mean_molecular_weight[0]
                    success_flags_5d[i_t, i_p, i_mh, i_co] = True
                    n_success_total += 1
                else:
                    mixing_ratios_5d[i_t, i_p, i_mh, i_co, :] = np.nan
                    mean_molecular_weight_5d[i_t, i_p, i_mh, i_co] = np.nan
                    success_flags_5d[i_t, i_p, i_mh, i_co] = False
                    n_failed_total += 1

                current_iteration += 1

        progress_pct = 100 * current_iteration / total_iterations
        print(f"  Progress: {current_iteration}/{total_iterations} ({progress_pct:.1f}%) - Success: {n_success_total}, Failed: {n_failed_total}")

print(f"\n{'='*70}")
print(f"FastChem calculation complete:")
print(f"  Total calculations: {total_iterations}")
print(f"  Success: {n_success_total}/{total_iterations} ({100*n_success_total/total_iterations:.1f}%)")
print(f"  Failed: {n_failed_total}/{total_iterations} ({100*n_failed_total/total_iterations:.1f}%)")

# Write to npz
npz_filename = output_dir + 'fastchem_grid_5d.npz'
np.savez_compressed(
    npz_filename,
    temperature=T,
    pressure=p,
    M_H=M_H_grid,
    C_O=C_O_grid,
    mixing_ratios=mixing_ratios_5d,
    mean_molecular_weight=mean_molecular_weight_5d,
    success_flags=success_flags_5d,
    species_names=species_names
)
print(f"\nSaved full 5D grid to: {npz_filename}")
print(f"  Shape: T({n_T}) x P({n_p}) x [M/H]({n_MH}) x C/O({n_CO}) x Species({n_species})")
print(f"  File size: {os.path.getsize(npz_filename) / 1024**2:.1f} MB")

# Also write in log10
npz_log_filename = output_dir + 'fastchem_grid_5d_log10.npz'
np.savez_compressed(
    npz_log_filename,
    log10_temperature=safe_log10(T),
    log10_pressure=safe_log10(p),
    log10_M_H=np.array(M_H_grid, dtype=float),
    log10_C_O=safe_log10(C_O_grid),
    log10_mixing_ratios=safe_log10(mixing_ratios_5d),
    log10_mean_molecular_weight=safe_log10(mean_molecular_weight_5d),
    success_flags=success_flags_5d,
    species_names=species_names
)
print(f"Saved log10 5D grid to: {npz_log_filename}")
print(f"  File size: {os.path.getsize(npz_log_filename) / 1024**2:.1f} MB")

# Also write selected species
plot_species_indices = []
for species in plot_species:
    try:
        idx = species_names.index(species)
        plot_species_indices.append(idx)
    except ValueError:
        print(f"Warning: Species {species} not found in FastChem")

if plot_species_indices:
    selected_mixing_ratios = mixing_ratios_5d[:, :, :, :, plot_species_indices]
    np.savez_compressed(
        output_dir + 'fastchem_grid_selected.npz',
        temperature=T,
        pressure=p,
        M_H=M_H_grid,
        C_O=C_O_grid,
        mixing_ratios=selected_mixing_ratios,
        species_names=np.array(plot_species),
        species_labels=np.array(plot_species_labels)
    )
    print(f"Saved selected species to: {output_dir}fastchem_grid_selected.npz")

    np.savez_compressed(
        output_dir + 'fastchem_grid_selected_log10.npz',
        log10_temperature=safe_log10(T),
        log10_pressure=safe_log10(p),
        log10_M_H=np.array(M_H_grid, dtype=float),
        log10_C_O=safe_log10(C_O_grid),
        log10_mixing_ratios=safe_log10(selected_mixing_ratios),
        species_names=np.array(plot_species),
        species_labels=np.array(plot_species_labels)
    )
    print(f"Saved selected species (log10) to: {output_dir}fastchem_grid_selected_log10.npz")

# Plot for solar metallicity and C/O
if n_success_total > 0 and plot_species_indices:
    print("\nGenerating verification plot...")

    T_target = 1000.0
    MH_target = 0.0
    CO_target = 0.55

    T_idx = np.argmin(np.abs(T - T_target))
    MH_idx = np.argmin(np.abs(M_H_grid - MH_target))
    CO_idx = np.argmin(np.abs(C_O_grid - CO_target))

    T_actual = T[T_idx]
    MH_actual = M_H_grid[MH_idx]
    CO_actual = C_O_grid[CO_idx]

    plt.figure(figsize=(10, 6))

    for i, idx in enumerate(plot_species_indices):
        plt.plot(mixing_ratios_5d[T_idx, :, MH_idx, CO_idx, idx], p,
                label=plot_species_labels[i], marker='o')

    plt.xscale('log')
    plt.yscale('log')
    plt.gca().invert_yaxis()
    plt.xlabel("Mixing ratios")
    plt.ylabel("Pressure (bar)")
    plt.title(f"FastChem: T={T_actual:.1f}K, [M/H]={MH_actual:+.2f}, C/O={CO_actual:.2f}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir + 'fastchem_sample.png', dpi=150)
    print(f"Saved plot to: {output_dir}fastchem_sample.png")
    plt.show()

# Remove the abundance files
print(f"\nCleaning up temporary files in {temp_dir}...")
shutil.rmtree(temp_dir)

print("\n" + "="*70)
print("Grid generation complete!")
print("="*70)
