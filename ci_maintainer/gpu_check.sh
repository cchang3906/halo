set -euo pipefail
sudo apt-get update -qq
sudo apt-get install -y -qq docker.io nvidia-driver-580-server "linux-modules-nvidia-580-server-$(uname -r)"
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null
sudo apt-get update -qq
sudo apt-get install -y -qq nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo modprobe nvidia
nvidia-smi
sudo docker pull public.ecr.aws/whitecircle/halo:hopper
sudo docker tag public.ecr.aws/whitecircle/halo:hopper halo:hopper
mkdir -p halo data
tar -xzf halo.tgz -C halo
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > gpu-memory.log &
sudo docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=64g --env-file hf.env -e HF_HOME=/data/hf -e TMPDIR=/data -v "$PWD/halo:/workspace" -v "$PWD/data:/data" -v "$PWD/tasks:/tasks" -w /workspace halo:hopper bash -lc "python scripts/training/sft.py examples/sft/gemma4/gemma4-26b-a4b-ci-maintainer-lora.yaml --max_steps=2 $*"
kill %1
echo "peak GPU memory, MiB: $(sort -n gpu-memory.log | tail -n 1)"
