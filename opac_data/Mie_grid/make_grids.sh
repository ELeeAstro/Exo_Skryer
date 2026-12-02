#!/bin/bash
# Make the optics grids listed in grids.txt (or the names given) with gen_lxmie_optics_grid.py.
#
#   PYTHON=~/LX-MIE/.venv/bin/python bash make_grids.sh              # every grid in grids.txt, skipping existing ones
#   PYTHON=... bash make_grids.sh --force                             # remake existing grids too
#   PYTHON=... bash make_grids.sh KCl Fe                              # only these
#
# PYTHON must import lxmie (README.md). Logs go to logs/<name>.log; a failed grid is reported and the rest go on.
cd "$(dirname "$0")" || exit 1
PYTHON=${PYTHON:-python}
force=0
names=()
for a in "$@"; do
  if [ "$a" = "--force" ]; then force=1; else names+=("$a"); fi
done
if [ ${#names[@]} -eq 0 ]; then
  while read -r line; do
    n=${line%%#*}; n=$(echo $n)
    [ -n "$n" ] && names+=("$n")
  done < grids.txt
fi
"$PYTHON" -c "import lxmie" || { echo "PYTHON=$PYTHON cannot import lxmie (see README.md)"; exit 1; }
mkdir -p logs
failed=()
for n in "${names[@]}"; do
  out=../cld/$(echo "$n" | tr '[:upper:]' '[:lower:]')_optics_grid.zarr.zip
  if [ -f "$out" ] && [ $force -eq 0 ]; then echo "skip $n ($out exists; --force to remake)"; continue; fi
  echo "$(date '+%F %T') $n"
  if "$PYTHON" -u gen_lxmie_optics_grid.py --nk "$n" > "logs/$n.log" 2>&1; then
    tail -1 "logs/$n.log"
  else
    echo "  FAILED: see logs/$n.log"; failed+=("$n")
  fi
done
[ ${#failed[@]} -eq 0 ] && echo "all done" || { echo "failed: ${failed[*]}"; exit 1; }
