---
title: Tracking a Docked Pose from Vina to MM/PBSA
date: 2026-12-12 20:00:00
updated: 2026-12-12 20:00:00
description: Use Python to trace a Vina model through a restarted GROMACS run and match contact counts to MM/PBSA energies by simulation time.
categories: Computational Biology
tags: [Python, Molecular Docking, GROMACS, Molecular Dynamics, MM-PBSA]
cover: https://s.kohaku.icu/2026/12/1797112204704.webp
toc_style_simple: true
standalone: true
opening_note: This tutorial grew out of my graduation project.
---

## 北京航空航天大学 毕业设计

有些文章只以英文提供。Some articles are only available in English, and this is one of them.一部の記事は英語でしか利用できません。これもその一つです。

This post shows how I traced a docked pose from AutoDock Vina through a restarted GROMACS run and matched contact counts to MM/PBSA energies by simulation time. The goal is to keep the score with its coordinates, then keep the model number through clustering, and finally join on simulation time.

I can give a ligand 44 extra contacts with one line of Python. All I have to do is pair each energy with the contact count in the same row. You can spot the bug using the timestamps alone.

```python
energy_ps = range(20_000, 100_001, 250)
contact_ps = range(20_000, 100_001, 100)
print(list(zip(energy_ps, contact_ps))[100])  # (45000, 30000)
```

Both lists start at 20 ns. The 101st energy belongs to **45 ns**, when the ligand has **zero** contacts within 0.35 nm of the protein. The 101st contact count is **44**, measured at **30 ns**. Python is perfectly happy with this arrangement.

The catch is that GROMACS recorded contacts every 100 picoseconds (ps), while I calculated an energy every 250 ps. By row 101, the two lists are 15 nanoseconds (ns) apart.

Try frame 2 in the slider. The energy belongs to 20.25 ns, halfway between two contact samples. Now jump to frame 101. At 45 ns there **is** a sample, and its value is zero. That's the difference between a missing measurement and a measured zero.

<iframe src="/lab/pose-tracking/frames.html" title="Compare row order and timestamp matching across 321 energy frames" width="100%" height="425" style="border:0;display:block" loading="lazy"></iframe>

I use two keys to keep this straight. A **run ID** tells me which docked pose and replica produced a file. A **timestamp** tells me which measurements inside that run I can compare. Here's how I build both, starting with the files AutoDock Vina writes.

## Where to get the structures

I started with the zinc-containing catalytic domain of human ADAMTS-5 and two ligands. The crystal structure already contains [GLPG1972](https://pubmed.ncbi.nlm.nih.gov/33719441/), so it gives me both a receptor and a reference pose.

| Input | Public source | What I use |
| --- | --- | --- |
| ADAMTS-5 | [RCSB PDB 6YJM](https://www.rcsb.org/structure/6YJM) | The deposited coordinates in mmCIF format. I kept both protein chains and their metal ions. |
| GLPG1972 | [RCSB ligand OU5](https://www.rcsb.org/ligand/OU5) | The chemical definition for atom identities and the bound coordinates from 6YJM for a visual check. |
| Second inhibitor | [PubChem CID 16664963](https://pubchem.ncbi.nlm.nih.gov/compound/16664963) | The structure in SDF format. `AI1023` is my local filename label. |

The docking poses, molecular dynamics (MD) trajectories and energy tables come from individual runs. I'll use my 100 ns run to show what to check in your own outputs. The frame counts follow from the sampling intervals. Your pose ranks and contact counts will depend on the simulation.

For the analysis snippets I use Python 3.10 or later with NumPy and pandas. Run the Python blocks in one session, starting in a folder containing your docking exports. If you already have the trajectories, run the imports below, set `run_id` from your own records and skip to [trajectory assembly](#reassemble-the-run-before-sampling-it).

```bash
python -m pip install numpy pandas
```

```python
from pathlib import Path
import json
import numpy as np
import pandas as pd
```

## Keep the score with its coordinates

My first check is a count. In the AI1023 export I found **64 models in the PDBQT file and 17 rows in the JSON energy array**.

<figure style="text-align:center;margin:1.25em auto">
  <img class="nolazyload" src="https://s.kohaku.icu/2026/12/1797112245702.webp" alt="An animated character looking around in confusion" width="240" height="240" loading="lazy" style="max-width:100%;height:auto;margin:0 auto 8px">
  <figcaption><em>Me looking for the other 47 rows.</em></figcaption>
</figure>

The docking script passed `energy_range=8.0` to `write_poses()` and left `energies()` at its [default of 3.0 kcal/mol](https://github.com/ccsb-scripps/AutoDock-Vina/blob/develop/build/python/vina/vina.py#L291-L358). The best score was −11.981. Model 17 scored −8.992, just inside the narrower window. Model 18 scored −8.891, just outside it.

For a new run I'd pass the same export options to both calls. Here is the export step for my zinc-containing receptor. It assumes you've prepared ligand PDBQT files and the AD4 grid maps for the receptor. The map prefix is the shared part of the map filenames. If you have existing Vina outputs, skip this block.

```python
from vina import Vina

inputs = {"AI1023": "adamts5_Inhibitor.pdbqt", "GLPG1972": "GLPG1972_H.pdbqt"}
options = dict(n_poses=64, energy_range=8.0)
for label, ligand in inputs.items():
    engine = Vina(sf_name="ad4", seed=42, cpu=16)
    engine.set_ligand_from_file(ligand)
    engine.load_maps("grids/ADAMTS5_6yjm_H_zn")
    engine.dock(exhaustiveness=64, n_poses=64, min_rmsd=1.0)
    engine.write_poses(f"{label}.pdbqt", **options)
    scores = engine.energies(**options)
    Path(f"{label}.json").write_text(json.dumps({"energies": scores.tolist()}))
```

For the existing run, each PDBQT `MODEL` already carries a `REMARK VINA RESULT` line. Reading the score and coordinates from the same block gives me a way to check the JSON independently. These are the fields I use inside `read_poses()`.

```python
def read_poses(text):
    rank = None
    for line in text.splitlines():
        if line.startswith("MODEL "):
            if rank is not None:
                raise ValueError("Missing ENDMDL")
            rank, score, atoms = int(line.split()[1]), None, []
        elif line.startswith("REMARK VINA RESULT:"):
            score = float(line.split()[3])
        elif line.startswith(("ATOM  ", "HETATM")):
            atoms.append([float(line[i:i+8]) for i in (30, 38, 46)])
        elif line.startswith("ENDMDL"):
            if rank is None or score is None or not atoms:
                raise ValueError("Incomplete pose")
            yield rank, score, np.mean(atoms, axis=0)
            rank = None
    if rank is not None:
        raise ValueError("Truncated PDBQT")
```

The XYZ fields occupy fixed columns. Splitting an atom line on whitespace makes the result depend on whether the chain field is blank. I slice the columns and average all the listed atoms, including any explicit hydrogens, to reproduce the original centroid in ångströms.

## Keep the model number through clustering

I check the first eight model scores against the JSON if I have it. I keep poses within 2 kcal/mol of that ligand's best score and at or below −6 kcal/mol. All 16 pass here. This is also where I check that the model numbers still match the order of the score rows.

```python
def candidates(label):
    models = list(read_poses(Path(f"{label}.pdbqt").read_text()))
    if not models:
        raise ValueError(f"No MODEL records for {label}")
    path = Path(f"{label}.json")
    scores = json.loads(path.read_text())["energies"] if path.exists() else None
    limit = min(models[0][1] + 2.0, -6.0)
    for row, (rank, score, xyz) in enumerate(models[:8]):
        if rank != row + 1:
            raise ValueError(f"Unexpected model order for {label}")
        if scores is not None:
            if row >= len(scores) or abs(score - scores[row][0]) > 0.001:
                raise ValueError(f"Score mismatch for {label}, model {rank}")
        if score <= limit:
            yield label, rank, score, xyz
```

I pool them for this receptor, sort by score from lowest to highest, then break ties by model number. Each new centroid joins the nearest cluster within 3 Å or starts a new one. The order matters because every assignment moves the center.

```python
def cluster(points, cutoff=3.0):
    centers, counts = [], []
    for point in points:
        if centers:
            d = np.linalg.norm(np.asarray(centers) - point, axis=1)
            i = int(d.argmin())
            if d[i] <= cutoff:
                counts[i] += 1
                centers[i] += (point - centers[i]) / counts[i]
                yield i + 1
                continue
        centers.append(point.copy())
        counts.append(1)
        yield len(centers)
```

The update `center += (point - center) / count` gives the new mean without rereading the earlier points. I keep the original model number in its own column so I can trace a row back to its PDBQT block after sorting.

```python
rows = [*candidates("AI1023"), *candidates("GLPG1972")]
poses = pd.DataFrame(rows, columns=["ligand", "model", "score", "xyz"])
poses = poses.sort_values(["score", "model"])
poses["pocket"] = list(cluster(poses["xyz"]))
print(pd.crosstab(poses.pocket, poses.ligand))
print(poses.query("pocket == 2")[["ligand", "model", "score"]])
```

I use P1 and P2 as local names for the two clusters. In my run, P2 contained AI1023 models **5, 7 and 8**. Model 5 had the lowest score of the three. I used that pose to start three replicas and picked the second replica for this walkthrough.

```python
# Set these from the pose and replica that actually started your run.
label, model, replica = "AI1023", 5, "rep02"
pose = poses.set_index(["ligand", "model"]).loc[(label, model)]
run_id = f"ADAMTS5_6YJM_Zn/{label}/model{model}/P{pose.pocket}/{replica}"
```

<figure style="text-align:center;margin:1.25em auto">
  <img class="nolazyload" src="https://s.kohaku.icu/2026/12/1797112101995.webp" width="2400" height="1600" loading="lazy" style="width:100%;height:auto" alt="AI1023 model 5 in orange against the two grey protein chains of the ADAMTS-5 model.">
  <figcaption><em>The starting pose in PyMOL. The small blue sphere marks the centroid of AI1023 model 5.</em></figcaption>
</figure>

It's worth looking at both chains before writing a distance selection. The prepared receptor contains two zinc ions. The selection `cog of group "ZN"` returns the midpoint between them. To measure a distance to the zinc in chain A, I'd select that ion explicitly.

## Reassemble the run before sampling it

The main `_md.xtc` for this replica ends at 41.85 ns. The next file is `part0003`, which sounds suspicious until you look at its first timestamp, 41.90 ns. The simulation saved coordinates every 50 ps. Those two frames are neighbors.

<img class="nolazyload" src="https://s.kohaku.icu/2026/12/1797112272452.webp" width="800" height="417" loading="lazy" style="height:auto" alt="The main XTC and three continuation files cover 0 to 100 ns. Two independent reads produce a 100 ps structural trace and a 250 ps energy input.">

Here are the two [GROMACS concatenation commands](https://manual.gromacs.org/2026.1/onlinehelp/gmx-trjcat.html) for this run. Both read the original segments. If you sample every 100 ps first, the 20.25 ns frame is already gone by the time you ask for it.

```bash
# Bash, in the production directory for rep02
base=adamts5_inhibitor_zn_p2_pose5_md
parts=("$base.xtc" "$base".part*.xtc)

gmx trjcat -f "${parts[@]}" -o structural.xtc -dt 100
gmx trjcat -f "${parts[@]}" -o endpoint.xtc \
    -b 20000 -e 100000 -dt 250
```

I check the first time, last time and gaps in each output. With both endpoints included, `(100000 - 20000) / 250 + 1` gives 321 energy frames. A count alone can miss a duplicated timestamp sitting next to a gap.

## Fit the protein and measure the ligand

For structural analysis I combined `Protein` and the ligand group `UNL` into a group called `Protein_Ligand` in `full_index.ndx`. I used that selection twice, once for the reduced topology and once for the trajectory. The atom order in those two files has to agree.

I run [`gmx trjconv`](https://manual.gromacs.org/2026.1/onlinehelp/gmx-trjconv.html) in separate passes to remove jumps across periodic boundaries, center the protein and fit the backbone. After the first pass, the smaller system needs its own index.

<details>
<summary>Show the Bash commands for the three passes</summary>

```bash
full=(-s "$base.tpr" -n full_index.ndx)
printf 'Protein_Ligand\n' | gmx convert-tpr "${full[@]}" -o analysis_system.tpr
printf 'Protein_Ligand\n' | gmx trjconv "${full[@]}" \
    -f structural.xtc -pbc nojump -o md_nojump.xtc

printf 'q\n' | gmx make_ndx -f analysis_system.tpr -o analysis_system.ndx
small=(-s analysis_system.tpr -n analysis_system.ndx)
printf 'Protein\nSystem\n' | gmx trjconv "${small[@]}" \
    -f md_nojump.xtc -center -pbc mol -ur compact -o md_center.xtc
printf 'Backbone\nSystem\n' | gmx trjconv "${small[@]}" \
    -f md_center.xtc -fit rot+trans -o md_fit.xtc
```

</details>

The order of the group names in each `printf` is part of the calculation. I keep those answers in the script next to the command.

```bash
# Bash, with the reduced topology, index and fitted trajectory
args=(-s analysis_system.tpr -n analysis_system.ndx -f md_fit.xtc)

printf 'Backbone\nUNL\n' | gmx rms "${args[@]}" -o rmsd_ligand.xvg
printf 'Protein\nUNL\n' | gmx mindist "${args[@]}" \
    -d 0.35 -on contacts.xvg -od minimum_distance.xvg
```

In [`gmx rms`](https://manual.gromacs.org/2026.1/onlinehelp/gmx-rms.html) the first answer selects the atoms used for the fit and the second selects the atoms whose root mean square deviation (RMSD) I measure. Fitting the ligand to itself would remove the translation and rotation I want to see. As a quick check, I look for `UNL after lsq fit to Backbone` in the XVG subtitle.

The [`gmx mindist`](https://manual.gromacs.org/2026.1/onlinehelp/gmx-mindist.html) command writes two files. `-on` counts protein–ligand atom pairs below 0.35 nm. `-od` gives the shortest distance. One residue can contribute many pairs, and zero pairs is a valid observation.

## Read the right energy table

I used `gmx_MMPBSA` to estimate the energy of each snapshot with the molecular mechanics/Poisson–Boltzmann surface area (MM/PBSA) method. I kept the original atom numbering on this branch and used the centered, full-system trajectory. These estimates omit conformational entropy.

Here's an easy way to select the wrong atoms. In my structural index, group 23 meant `Protein_Ligand`. In the MM/PBSA index, **the same number** meant `MMPBSA_Receptor`, containing 6,575 protein atoms, two zinc ions and six calcium ions. I checked that all 38 ligand atoms belonged to the separate `UNL` group before passing the two group numbers to `-cg`.

I requested the per-frame CSV with `-eo FINAL_RESULTS_MMPBSA.csv`. The export contains four tables with a `TOTAL` column. Each starts at frame 1. I want the one headed `Delta Energy Terms`, which gives the complex contribution minus the receptor and ligand contributions.

Here's the core of the parser for that single-model export. It stops at the next blank line so a later table can't get appended by accident.

```python
from io import StringIO
from itertools import takewhile

def delta_table(text):
    lines = text.splitlines()
    marker = "Delta Energy Terms"
    if lines.count(marker) != 1:
        raise ValueError("Expected one PB delta block")
    start = lines.index(marker) + 1
    block = takewhile(str.strip, lines[start:])
    return pd.read_csv(StringIO("\n".join(block)),
                       usecols=["Frame #", "TOTAL"])
```

The CSV has frame **numbers**. To get frame **times**, I saved the timestamps from the actual MM/PBSA input trajectory in `pb_times_ps.txt`. On your own run, [`gmx traj`](https://manual.gromacs.org/2026.1/onlinehelp/gmx-traj.html) can write a small file with one row per frame. I ask for the ligand center of mass to keep the output small, then take the time column.

```bash
# Use the same topology, index and trajectory you gave gmx_MMPBSA
printf 'UNL\n' | gmx traj -s "$base.tpr" -n mmpbsa_full.ndx \
    -f full_system_center.xtc -com -ox clock.xvg -tu ps -xvg none
awk 'NF {print $1}' clock.xvg > pb_times_ps.txt
```

I used every frame in that trajectory. If you select a subset inside MM/PBSA, apply that selection to the timestamp list too. Back in Python, point `run_dir` at the directory containing the CSV, the timestamp list and the two XVGs from this replica. Adjust the starting time, end time and sampling intervals for your own files.

```python
run_dir = Path("rep02")
start, end = 20_000, 100_000  # ps, both endpoints included
md_step, pb_step = 100, 250
csv_path = run_dir / "FINAL_RESULTS_MMPBSA.csv"
pb = delta_table(csv_path.read_text(encoding="utf-8"))
times = np.loadtxt(run_dir / "pb_times_ps.txt")

np.testing.assert_array_equal(times, np.arange(start, end + 1, pb_step))
np.testing.assert_array_equal(pb["Frame #"], np.arange(1, len(times) + 1))
if not np.isfinite(pb["TOTAL"]).all():
    raise ValueError("Non-finite energy")
pb.index = pd.Index(times.astype(int), name="time_ps")
```

I keep integer picoseconds as the index because both outputs here land exactly on that grid. The check comes before the cast. Otherwise `astype(int)` could quietly turn a fractional time into a match.

## Join on simulation time

The two XVGs contain `#` comments, `@` directives and two numeric columns. I check the full time axis before trimming the first 20 ns. A single missing sample is much easier to diagnose here than after a join.

```python
def xvg(path, name):
    t, y = np.loadtxt(path, comments=("#", "@"), unpack=True)
    np.testing.assert_array_equal(t, np.arange(0, end + 1, md_step))
    if not np.isfinite(y).all():
        raise ValueError(f"Non-finite measurement in {path}")
    return pd.Series(y, index=t.astype(int), name=name)

rmsd = xvg(run_dir / "rmsd_ligand.xvg", "rmsd_nm")
pairs = xvg(run_dir / "contacts.xvg", "contacts")
if (pairs < 0).any() or (pairs % 1 != 0).any():
    raise ValueError("Expected nonnegative integer contact counts")

md = pd.concat([rmsd, pairs.astype(int)], axis=1).loc[start:end]
md.index.name = "time_ps"
paired = md.join(pb, how="inner", validate="one_to_one")
```

<img class="nolazyload" src="https://s.kohaku.icu/2026/12/1797112292808.webp" width="800" height="336" loading="lazy" style="height:auto" alt="The MD grid has a sample every 100 ps and MM/PBSA every 250 ps. The first three shared times are 20.00, 20.50 and 21.00 ns.">

The two grids line up every 500 ps, the least common multiple of 100 and 250. That gives me a test I can write before looking at a single energy.

```python
from math import lcm

step = lcm(md_step, pb_step)
if start % md_step == 0:
    np.testing.assert_array_equal(paired.index, np.arange(start, end + 1, step))
else:
    expected = np.arange(start, end + 1, pb_step)
    np.testing.assert_array_equal(paired.index, expected[expected % md_step == 0])
paired["run_id"] = run_id
paired.to_csv(run_dir / "paired_frames.csv")
print(len(md), len(pb), len(paired))  # 801 321 161
print(paired[paired["Frame #"].isin([1, 101, len(pb)])])
```

I like to spot-check the first and last matches plus the frame that prompted the question. Here are the three rows from my run.

| PB frame | 1 | 101 | 321 |
| :--- | ---: | ---: | ---: |
| Time (ns) | 20 | 45 | 100 |
| Ligand RMSD (nm) | 1.112 | 4.623 | 7.260 |
| Contacts | 52 | 0 | 21 |
| ΔTOTAL (kcal/mol) | −14.26 | +0.15 | −19.61 |

I keep all 801 samples when I summarize contacts and all 321 frames when I average energy. The 161-row intersection is for questions that need both measurements at the same instant. For multiple replicas I join on `["run_id", "time_ps"]` and keep `validate="one_to_one"`.

One last check is to try frame 321 in the slider. Pairing by row lands at 52 ns. The timestamp takes you to the last frame at 100 ns. That 48 ns difference is easy to spot at the end of a run. At frame 2 it's just 150 ps, which is why I let the time axis catch it for me.
