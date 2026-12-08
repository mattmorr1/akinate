#!/bin/bash
# Expand studies.txt / askers.txt (`name ... reps`) into one task line per replicate: `name ... r` (reps 0 -> r 0 or -).
awk '!/^#/ && NF { n = $NF; $NF = ""; sub(/ $/, ""); if (n == 0) print $0, ($1 == "agree" ? "-" : 0);
     else for (r = 1; r <= n; r++) print $0, r }' "$1"
