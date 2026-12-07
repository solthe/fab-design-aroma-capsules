#!/bin/bash
# Stops this project's experiment jobs on rosetta22 at 17:00 local time (user request, 2026-12-07).
# Targets only processes that (1) belong to this user, (2) run with cwd = fab/sim and
# (3) are one of our experiment scripts. Logs what it did to runs/v2/stop_1700.log.
SIM=/data/rbg/users/pblascof/compfab/fab/sim
LOG=$SIM/runs/v2/stop_1700.log
PAT='bench.py --methods|e16_optimality.py|e17_bead_burst.py|e18_evppi.py|e19_probe.py|e20_fresh.py|e21_sub.py|e22_lloyd.py|e23_modelform.py|e23b_calib.py|e13_sizes.py|e15_design_space.py'
[ "$(hostname -s)" = "rosetta22" ] || { echo "not rosetta22, exiting" >> "$LOG"; exit 1; }

targets() {
  for p in $(pgrep -u "$(id -u)" -f "python.*($PAT)"); do
    [ "$(readlink /proc/$p/cwd 2>/dev/null)" = "$SIM" ] && echo "$p"
  done
}

now=$(date +%s); stop=$(date -d "today 17:00" +%s)
echo "$(date) stopper started (pid $$), will act at $(date -d @$stop)" >> "$LOG"
[ "$now" -lt "$stop" ] && sleep $((stop - now))

{
  echo "== $(date) stopping jobs"
  for p in $(targets); do echo "TERM $p $(tr '\0' ' ' </proc/$p/cmdline | sed 's#.*bin/python ##')"; done
  echo "-- last log lines before stop"
  for f in $SIM/runs/v2/bo2/*.log $SIM/runs/v2/e16_*_K*.log $SIM/runs/v2/e18_eval_*.log $SIM/runs/v2/e19_opt_s*.log $SIM/runs/v2/e22_*.log; do
    [ -f "$f" ] && echo "$(basename "$f"): $(grep -vi warn "$f" | tail -1 | cut -c1-160)"
  done
} >> "$LOG" 2>&1
P=$(targets); [ -n "$P" ] && kill -TERM $P 2>/dev/null
sleep 60
P=$(targets); if [ -n "$P" ]; then echo "$(date) KILL (still alive after 60 s): $P" >> "$LOG"; kill -KILL $P 2>/dev/null; fi
sleep 5
echo "$(date) done; remaining matching jobs: $(targets | wc -w)" >> "$LOG"
