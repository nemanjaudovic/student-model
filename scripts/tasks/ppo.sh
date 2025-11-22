### Load WC Env
source /home/HPCBase/tools/module-5.2.0/init/profile.sh
module use /home/HPCBase/modulefiles/
module purge

source /home/HPCBase/tools/anaconda3/etc/profile.d/conda.sh
conda init bash
conda activate /home/share/huadjyin/home/nemanjaudovic/.conda/envs/evo2_c
echo 'Conda environment activated: evo2_c'
source /home/share/huadjyin/home/nemanjaudovic/envs/evo2_c.sh

##Config NCCL
export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_GID_INDEX=3
export NCCL_IB_TIMEOUT=23
export NCCL_IB_RETRY_CNT=7
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1

##Config nnodes node_rank master_addr
NNODES=$1
GPUS=$2
HOSTFILE=$3
HOST=`hostname`
flock -x ${HOSTFILE} -c "echo ${HOST} >> ${HOSTFILE}"
MASTER_IP=`head -n 1 ${HOSTFILE}`
echo $MASTER_IP

HOST_RANK=`sed -n "/${HOST}/=" ${HOSTFILE}`
let NODE_RANK=${HOST_RANK}-1


DISTRIBUTED_ARGS="
   --nproc_per_node $GPUS \
   --nnodes $NNODES \
   --node_rank $NODE_RANK \
   --master_addr $MASTER_IP \
   --master_port 30369
"
echo $DISTRIBUTED_ARGS

echo "
torchrun.sh ---------------
NNODES=${NNODES},
HOST=${HOST},
HOSTFILE=${HOSTFILE},
MASTER_IP=${MASTER_IP},
HOST_RANK=${HOST_RANK},
NODE_RANK=${NODE_RANK}
---------------------------"

export project_root=/home/share/huadjyin/home/nemanjaudovic/projects/1student_model
cd $project_root

torchrun --nproc_per_node=$GPUS --nnodes=${NNODES} --node_rank=${NODE_RANK} --master_addr=${MASTER_IP} --master_port=29622 kd_pretrain_v3.py \
#CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 --master_port=29622 kd_pretrain_v3.py \
   # wandb.mode=disabled 