#!/bin/bash
# Daily status of an IFW dataset campaign (light: reads files only, safe on the login node).
#   bash campaign_status.sh [campaign] [rows]        e.g. bash campaign_status.sh ds_v1 41-168
# Writes $FW3D_RUNS/<campaign>/status/<date>.md and status/latest.md; prints the same text.
set -uo pipefail
. "$(dirname "$0")/lib.sh"
CAMP=${1:-ds_v1}; ROWS=${2:-}
OUT=$FW3D_RUNS/$CAMP; mkdir -p "$OUT/status"
REP=$OUT/status/$(date +%F).md
{
echo "# $CAMP status $(date '+%F %H:%M')"
echo
echo "## PBS jobs"
echo '```'
bash -lc "qstat -u $USER -t 2>/dev/null" | tail -n +4 || echo "(qstat unavailable)"
echo '```'
echo
echo "## Cases"
n_done=0; n_fail=0; n_run=0; n_inv=0; fails=""
for s in "$OUT"/*_L0_np6/STATUS; do
    [ -e "$s" ] || continue
    st=$(cat "$s"); c=$(basename "$(dirname "$s")")
    case $st in done) n_done=$((n_done+1));; running) n_run=$((n_run+1));; invalid) n_inv=$((n_inv+1));;
                *) n_fail=$((n_fail+1)); fails="$fails $c($st)";; esac
done
echo "- done $n_done, running $n_run, failed $n_fail, invalid $n_inv"
[ -n "$fails" ] && echo "- FAILED:$fails"
new=$(find "$OUT" -maxdepth 2 -name STATUS -newermt '-24 hours' 2>/dev/null | xargs -r grep -l '^done' | wc -l)
echo "- finished in the last 24 h: $new"
big=$(du -sm "$OUT"/*_L0_np6 2>/dev/null | awk '$1 > 50 {print $2" "$1"MB"}')
[ -n "$big" ] && echo "- WARNING cases over 50 MB (fields not cleaned?): $(echo $big | tr '\n' ' ')"
# --- estimated end of the whole dataset (1024 rows; rows 1-40 done before ds_v1: pilot + packed test)
TOTAL=${TOTAL:-1024}; PRE=${PRE_DONE:-40}
d3=$(find "$OUT" -maxdepth 2 -name STATUS -newermt '-72 hours' 2>/dev/null | xargs -r grep -l '^done' | wc -l)
first=$(find "$OUT" -maxdepth 2 -name STATUS 2>/dev/null | xargs -r grep -l '^done' | xargs -r stat -c %Y | sort -n | head -1)
if [ -n "$first" ] && [ $(( $(date +%s) - first )) -lt 259200 ]; then span_d=$(awk -v s="$(( $(date +%s) - first ))" 'BEGIN{print (s<21600?0.25:s/86400)}'); else span_d=3; fi
left=$(( TOTAL - PRE - n_done ))
if [ "$d3" -gt 0 ]; then
    rate=$(awk -v n="$d3" -v d="$span_d" 'BEGIN{printf "%.1f", n/d}'); src="measured over the last $(awk -v d="$span_d" 'BEGIN{printf "%.1f", d}') days"
else
    rate=${PLAN_RATE:-140}; src="planned rate, no case finished yet (4 jobs x 4 cases, queue free)"
fi
eta=$(awk -v l="$left" -v r="$rate" 'BEGIN{printf "%d", (r>0? l/r*86400 : 0)}')
echo "- dataset: $(( PRE + n_done )) / $TOTAL done ($n_done in $CAMP + $PRE from the pilot), $left to go"
echo "- rate: $rate cases/day ($src)"
echo "- ESTIMATED END OF DATASET: $(date -d "@$(( $(date +%s) + eta ))" +%F) (if all remaining batches are submitted back to back)"
echo
echo "## Disk"
echo "- campaign dir: $(du -sh "$OUT" | cut -f1)"
timeout 20 quota -s 2>/dev/null | awk 'NR>2 && NF>=4 {print "- quota: used "$2" of "$3}' | tail -1
echo
echo "## Quality (ds_collect)"
if [ -n "$ROWS" ] && py "$HPC/ds_collect.py" "$HPC/ds_plan.csv" "$OUT" --rows "$ROWS" > /dev/null 2>&1; then
    sed -n '3,9p' "$OUT/ds_summary.md"
else
    echo "(ds_collect not run)"
fi
} > "$REP" 2>&1
cp "$REP" "$OUT/status/latest.md"
cat "$REP"
