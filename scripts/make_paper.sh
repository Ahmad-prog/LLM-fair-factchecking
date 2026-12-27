#!/usr/bin/env bash
# Every table, figure and number of the paper from the result files (CPU only, about 15 minutes; the two
# bootstraps take most of it). Reads paper_results/ (the paper's runs) unless RES=<dir> is given, and writes
# into out/. Needs data/bm8_parallel.json (README, Dataset) for the subjects and the appendix data tables.
#   bash scripts/make_paper.sh            # everything
#   FAST=1 bash scripts/make_paper.sh     # skip the two bootstraps and reuse the shipped boot_final.json and
#                                         # perlang_full/orbit_ladder_numbers.json
# The KLAR numbers need the LSI clone (README, KLAR): python src/paper/klar_bootstrap.py; python src/paper/klar_arabic_format.py
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
set -e
PY=${PYTHON:-python}
RES=${RES:-paper_results}
mkdir -p out/tables
if [ -z "$FAST" ]; then
  $PY src/paper/boot_final.py --dir "$RES/scores" --B 10000 --out out/boot_final.json     # Table 1 and Section 5.2 intervals
  $PY src/paper/orbit_ladder.py "$RES" out/orbit_ladder_numbers.json 10000                # Section 5.2, appendix ORBIT table
  cmp -s <($PY -c "import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps([d[k] for k in ('table','point','claims','subjects')]))" out/boot_final.json) \
         <($PY -c "import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps([d[k] for k in ('table','point','claims','subjects')]))" "$RES/boot_final.json") \
    && echo "boot_final: same numbers as $RES/boot_final.json" || echo "boot_final: DIFFERS from $RES/boot_final.json"
  cmp -s out/orbit_ladder_numbers.json "$RES/perlang_full/orbit_ladder_numbers.json" \
    && echo "orbit ladder: same as the shipped file" || echo "orbit ladder: DIFFERS from the shipped file"
fi
$PY src/paper/main_table.py "$RES" out/results_numbers.json > out/tables/tab_main.tex      # Table 1
$PY src/paper/fig_gaps.py "$RES/boot_final.json" out/fig_gaps.pdf                          # Figure 2
$PY src/paper/fig_overview.py out/fig_overview.pdf                                         # Figure 1 (schematic)
$PY src/paper/depth_foldB.py "$RES" out/depth_foldB.json                                   # Section 4, why three layers
$PY src/paper/appendix_tables.py "$RES" data/bm8_parallel.json out/tables > out/appendix_tables.log   # appendix tables
$PY src/paper/orbit_table.py "$RES/perlang_full/orbit_ladder_numbers.json" out/tables      # appendix ORBIT table
$PY src/paper/probe_share.py "$RES" out/tables                                             # appendix probe table
$PY src/paper/paper_numbers.py "$RES"                                                      # every number in the text
echo "tables in out/tables, figures in out/, numbers in $RES/paper_numbers.json"
