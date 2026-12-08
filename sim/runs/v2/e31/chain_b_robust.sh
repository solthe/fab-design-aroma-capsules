#!/bin/bash
# wait for an E31b nominal queue to finish, then run robust 3D designs (H8) on the same GPU
cd /data/rbg/users/pblascof/compfab/fab/sim
LOG=$1; G=$2; shift 2
until grep -q QUEUE_DONE $LOG; do sleep 30; done
runs/v2/e31/queue_b.sh $G "--robust 1 --dx 0.2 --budget 1500" "$@"
