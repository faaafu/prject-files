import nbformat

def patch_notebook(path):
    with open(path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)

    for i, cell in enumerate(nb.cells):
        if cell.cell_type != 'code':
            continue

        # ── Cell 10: replace smiles_to_morgan_fp with new MorganGenerator API ──
        if i == 10 and 'def smiles_to_morgan_fp' in cell.source:
            cell.source = cell.source.replace(
                """def smiles_to_morgan_fp(smiles, radius=2, nBits=2048):
    \"\"\"Convert SMILES to Morgan fingerprint\"\"\"
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(nBits, dtype=np.int8)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nBits)
        return np.array(fp, dtype=np.int8)
    except:
        return np.zeros(nBits, dtype=np.int8)""",
                """# Use the new MorganGenerator API (replaces deprecated GetMorganFingerprintAsBitVect)
from rdkit.Chem import rdFingerprintGenerator as _rdFPGen
_MORGAN_GEN = _rdFPGen.GetMorganGenerator(radius=2, fpSize=2048)

def smiles_to_morgan_fp(smiles, radius=2, nBits=2048):
    \"\"\"Convert SMILES to Morgan fingerprint using MorganGenerator (RDKit >= 2023).\"\"\"
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(nBits, dtype=np.int8)
        fp = _MORGAN_GEN.GetFingerprintAsNumPy(mol)
        return fp.astype(np.int8)
    except:
        return np.zeros(nBits, dtype=np.int8)"""
            )
            print(f"✅ Cell {i}: updated smiles_to_morgan_fp to MorganGenerator API")

        # ── Cell 48: replace process_synthetic_dataset with fast, capped version ──
        if i == 48 and 'def process_synthetic_dataset' in cell.source:
            cell.source = """def process_synthetic_dataset(filepath, model, feature_cols, gas_descriptors,
                               gas_pairs_list, max_samples=500):
    \"\"\"
    Fast synthetic dataset screening.
    - Uses new RDKit MorganGenerator (no deprecation warnings).
    - Fingerprints computed ONCE per dataset, reused across all gas pairs.
    - max_samples caps rows read so screening completes in ~1 min.
    \"\"\"
    import time
    t0 = time.time()
    print(f"\\nProcessing {filepath}...")

    try:
        # Only read max_samples rows from disk — fast even on 1M-row files
        synth_df = pd.read_csv(filepath, nrows=max_samples)
    except Exception as e:
        print(f"  Could not load {filepath}: {e}")
        return None

    print(f"  Loaded {len(synth_df)} polymers (capped at {max_samples})")

    # Detect SMILES column
    smiles_col = next((c for c in ['SMILES', 'Smiles', 'smiles'] if c in synth_df.columns), None)
    if smiles_col is None:
        print("  No SMILES column found — skipping.")
        return None

    # ── Fingerprints: computed ONCE, reused for every gas pair ──────────────
    print("  Generating Morgan fingerprints (MorganGenerator)...")
    fps = [smiles_to_morgan_fp(s) for s in synth_df[smiles_col]]
    fp_df = pd.DataFrame(fps, columns=[f'bit_{i}' for i in range(2048)], dtype=np.int8)
    print(f"  Fingerprints ready for {len(fp_df)} polymers  ({time.time()-t0:.1f}s)")

    # ── Gas-pair loop: only gas features change each iteration ──────────────
    print(f"  Predicting across {len(gas_pairs_list)} gas pairs...")
    all_predictions = []

    for _, row in tqdm(gas_pairs_list.iterrows(), total=len(gas_pairs_list), desc="  Gas pairs"):
        gas_a, gas_b = row['gas_1'], row['gas_2']
        if gas_a not in gas_descriptors or gas_b not in gas_descriptors:
            continue

        # Scalar assignments — very fast (no copies of 2048-col df)
        fp_df['A_kinetic_diameter']      = gas_descriptors[gas_a]['kinetic_diameter']
        fp_df['B_kinetic_diameter']      = gas_descriptors[gas_b]['kinetic_diameter']
        fp_df['A_critical_temperature']  = gas_descriptors[gas_a]['critical_temperature']
        fp_df['B_critical_temperature']  = gas_descriptors[gas_b]['critical_temperature']
        fp_df['A_polarizability']        = gas_descriptors[gas_a]['polarizability']
        fp_df['B_polarizability']        = gas_descriptors[gas_b]['polarizability']

        fp_df['diff_kinetic_diameter']     = fp_df['A_kinetic_diameter']     - fp_df['B_kinetic_diameter']
        fp_df['diff_critical_temperature'] = fp_df['A_critical_temperature'] - fp_df['B_critical_temperature']
        fp_df['diff_polarizability']       = fp_df['A_polarizability']       - fp_df['B_polarizability']

        fp_df['ratio_kinetic_diameter']     = fp_df['A_kinetic_diameter']     / (fp_df['B_kinetic_diameter']     + 1e-8)
        fp_df['ratio_critical_temperature'] = fp_df['A_critical_temperature'] / (fp_df['B_critical_temperature'] + 1e-8)
        fp_df['ratio_polarizability']       = fp_df['A_polarizability']       / (fp_df['B_polarizability']       + 1e-8)

        fp_df['absdiff_kinetic_diameter']     = fp_df['diff_kinetic_diameter'].abs()
        fp_df['absdiff_critical_temperature'] = fp_df['diff_critical_temperature'].abs()
        fp_df['absdiff_polarizability']       = fp_df['diff_polarizability'].abs()

        fp_df['interact_diff_kd_ratio_pol']  = fp_df['diff_kinetic_diameter']     * fp_df['ratio_polarizability']
        fp_df['interact_diff_tc_ratio_kd']   = fp_df['diff_critical_temperature'] * fp_df['ratio_kinetic_diameter']
        fp_df['interact_diff_pol_ratio_tc']  = fp_df['diff_polarizability']       * fp_df['ratio_critical_temperature']

        fp_df['diff_kinetic_diameter_sq']     = fp_df['diff_kinetic_diameter']     ** 2
        fp_df['ratio_critical_temperature_sq']= fp_df['ratio_critical_temperature']** 2
        fp_df['ratio_polarizability_sq']      = fp_df['ratio_polarizability']      ** 2
        fp_df['A_kinetic_diameter_sq']        = fp_df['A_kinetic_diameter']        ** 2
        fp_df['B_kinetic_diameter_sq']        = fp_df['B_kinetic_diameter']        ** 2

        X_synth = fp_df[feature_cols]
        log_sel = model.predict(X_synth)

        all_predictions.append(pd.DataFrame({
            'SMILES':          synth_df[smiles_col].values,
            'gas_pair':        f'{gas_a}/{gas_b}',
            'gas_1':           gas_a,
            'gas_2':           gas_b,
            'log_selectivity': log_sel,
            'selectivity':     10 ** log_sel
        }))

    print(f"  Done in {time.time()-t0:.1f}s  |  Physics: diffusion + solubility features")
    return pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()

# ── Extract gas pairs used in training ──────────────────────────────────────
if 'gas_1' in selectivity_data.columns and 'gas_2' in selectivity_data.columns:
    gas_pairs_used = selectivity_data[['gas_1', 'gas_2']].drop_duplicates().reset_index(drop=True)
    print(f"Using {len(gas_pairs_used)} gas pairs from training data:")
    for _, r in gas_pairs_used.iterrows():
        print(f"  {r['gas_1']}/{r['gas_2']}")
else:
    print("Warning: gas pair columns not found — using defaults")
    gas_pairs_used = pd.DataFrame({'gas_1': ['CO2', 'CO2', 'O2'], 'gas_2': ['CH4', 'N2', 'N2']})

# ── Screen synthetic datasets ────────────────────────────────────────────────
# max_samples = 500 → reads only 500 rows from each file (even 1M-row files).
# Increase to e.g. 5000 if you want more coverage; set to None for the full run.
MAX_SAMPLES = 500

synthetic_files = [
    ('datasetB.csv',       'synthetic_B_predictions.csv'),
    ('datasetC_0 (1).csv', 'synthetic_C_predictions.csv'),
    ('datasetD (1).csv',   'synthetic_D_predictions.csv'),
]

all_synthetic_predictions = []

for input_file, output_file in synthetic_files:
    preds = process_synthetic_dataset(
        input_file, xgb_tuned, feature_cols, gas_descriptors,
        gas_pairs_used, max_samples=MAX_SAMPLES
    )
    if preds is not None and not preds.empty:
        preds.to_csv(output_file, index=False)
        print(f"  Saved {len(preds):,} predictions → {output_file}\\n")
        all_synthetic_predictions.append(preds)

print("Synthetic dataset screening complete.")
"""
            print(f"✅ Cell {i}: replaced process_synthetic_dataset with fast, capped version")

    with open(path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)
    print("\\nNotebook saved.")

patch_notebook('polymer_selectivity_ml_pipeline.ipynb')
