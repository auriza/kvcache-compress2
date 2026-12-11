# Install Torch on CPU -- https://pytorch.org/get-started/locally/
python -m venv venv
. venv/bin/activate
pip install -U pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install transformers jupyter matplotlib

. venv/bin/activate
hf auth login
jupyter notebook 2> /dev/null &


# Install Torch on GPU cluster (CUDA 12.8)

# cluster alloc
squeue | grep -v 'PD' | sort -k7
sinfo
tmux
salloc -N1 -n16

# setup pytorch
conda create -n py312 python=3.12
conda activate py312
conda env config vars set PATH=/usr/local/cuda-12.2/bin:$PATH
conda env config vars set LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH
pip install -U pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install transformers jupyter matplotlib
pip install "flash-linear-attention[cuda]"
pip install causal-conv1d --extra-index-url https://wheels.astral.sh/simple/cu128/

conda activate py312
hf auth login
jupyter notebook --no-browser --ip=$(hostname -I) 2> /dev/null &
#conda deactivate
#conda remove -n py312 --all
