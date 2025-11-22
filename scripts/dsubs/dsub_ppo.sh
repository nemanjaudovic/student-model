#!/bin/bash
#DSUB -n nemanja-nt500m
#DSUB -A root.project.P24Z28400N0259_tmp
#DSUB -R 'cpu=60;gpu=4;mem=50000'
#DSUB -pn cyclone001-agent-1
#DSUB -N 1
#DSUB -eo /home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/errors/kd_v4.%J.%I.err
#DSUB -oo /home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/outs/kd_v4%J.%I.out

## Set scripts
RANK_SCRIPT="/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/scripts/tasks/ppo.sh"

###Set Start Path
JOB_PATH="/home/share/huadjyin/home/nemanjaudovic/projects/1student_model"

## Set NNODES
NNODES=1
GPUS=4

## Create nodefile
JOB_ID=${BATCH_JOB_ID}
NODEFILE=${JOB_PATH}/outputs/tmp/${JOB_ID}.nodefile
# touch ${NODEFILE}
touch $NODEFILE
cat $CCS_ALLOC_FILE | grep ^cyclone001-agent | awk '{print $1,"slots="$2}' > ${JOB_PATH}/outputs/tmp/${JOB_ID}.nodefile
cat $CCS_ALLOC_FILE | grep ^cyclone001-agent | awk '{print $1}' > ${NODEFILE}
cat ${CCS_ALLOC_FILE} > ${JOB_PATH}/outputs/tmp/CCS_ALLOC_FILE

cd ${JOB_PATH};/usr/bin/bash ${RANK_SCRIPT} ${NNODES} ${GPUS} ${NODEFILE}
