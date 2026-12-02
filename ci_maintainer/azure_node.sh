set -euo pipefail
NAME=$1
SIZE=$2
HOURS=$3
shift 3
GROUP=ci-maintainer
az group create -n "$GROUP" -l eastus -o none
az vm create -g "$GROUP" -n "$NAME" --image Ubuntu2404 --size "$SIZE" --admin-username azureuser --generate-ssh-keys --os-disk-size-gb 256 -o none
STOP=$(date -u -d "+$(python3 -c "print(int($HOURS * 60) + 30)") minutes" +%H%M)
az vm auto-shutdown -g "$GROUP" -n "$NAME" --time "$STOP" -o none
IP=$(az vm show -d -g "$GROUP" -n "$NAME" --query publicIps -o tsv)
scp -o StrictHostKeyChecking=accept-new nodes.zip key.env "azureuser@$IP:"
ssh "azureuser@$IP" "sudo apt-get update -qq && sudo apt-get install -y -qq unzip git curl build-essential && unzip -q nodes.zip && cp key.env qualia-nodes/ && cd qualia-nodes && (setsid nohup python3 ci_maintainer/run_node.py $HOURS $* > ~/node.log 2>&1 < /dev/null &)"
echo "started $NAME at $IP; it is shut down and released at $STOP UTC"
echo "log:     ssh azureuser@$IP tail -n 5 node.log"
echo "results: scp 'azureuser@$IP:qualia-nodes/results-*.tgz' ."
echo "remove:  az group delete -n $GROUP --yes --no-wait"
