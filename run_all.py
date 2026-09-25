"""Run the full pipeline. Usage: python run_all.py path/to/LLCP2023XPT.zip [--skip-ml]
All intermediate and output files are written to ./work/."""
import os, subprocess, sys
root = os.path.dirname(os.path.abspath(__file__))
work = os.path.join(root, "work"); os.makedirs(work, exist_ok=True)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
skip_ml = "--skip-ml" in sys.argv
steps = []
if args:
    steps.append(["01_subset.py", os.path.abspath(args[0])])
elif not os.path.exists(os.path.join(work, "brfss2023_subset.parquet")):
    sys.exit("Give the path to LLCP2023XPT.zip (CDC download) as the first argument.")
steps += [["02_analysis.py"], ["03_sensitivity.py"], ["04_spatial.py"], ["05_figures.py"]]
if not skip_ml:
    steps.append(["06_ml_models.py", "cvd_any", "costbar"])
steps += [["07_check_with_samplics.py"], ["08_table1.py"], ["09_report_tables.py"], ["10_dashboard.py"]]
for s in steps:
    print(f"\n>>> {s[0]}", flush=True)
    subprocess.run([sys.executable, os.path.join(root, "src", s[0])] + s[1:], cwd=work, check=True)
print("\nDone. Results are in ./work/")
