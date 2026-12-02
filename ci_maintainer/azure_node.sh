set -euo pipefail
NAME=$1
SIZE=$2
LOCATION=$3
HOURS=$4
shift 4
GROUP=ci-maintainer-$NAME
remove() {
    az group delete -n "$GROUP" --yes --no-wait
    echo "setup failed: $GROUP is being removed"
    exit 1
}
trap remove ERR INT TERM
az group create -n "$GROUP" -l "$LOCATION" -o none
az vm create -g "$GROUP" -n "$NAME" --image Ubuntu2404 --size "$SIZE" --admin-username azureuser --generate-ssh-keys --os-disk-size-gb 256 -o none
STOP=$(date -u -d "+$(awk "BEGIN{print int($HOURS * 60) + 30}") minutes" +%H%M)
az vm auto-shutdown -g "$GROUP" -n "$NAME" --time "$STOP" -o none
IP=$(az vm show -d -g "$GROUP" -n "$NAME" --query publicIps -o tsv)
echo "started $NAME at $IP; Azure stops and deallocates it at $STOP UTC"
echo "remove:  az group delete -n $GROUP --yes --no-wait"
[ $# -gt 0 ] || exit 0
scp -o StrictHostKeyChecking=accept-new nodes.zip "azureuser@$IP:"
grep '^NEBIUS_API_KEY=' .env | ssh "azureuser@$IP" 'cat > key.env'
ssh "azureuser@$IP" "sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq unzip git curl build-essential && unzip -q nodes.zip && cp key.env qualia-nodes/ && cd qualia-nodes && (setsid nohup python3 ci_maintainer/run_node.py $HOURS $* > ~/node.log 2>&1 < /dev/null &)"
sleep 90
ssh "azureuser@$IP" "grep ' started ' node.log"
echo "log:     ssh azureuser@$IP tail -n 5 node.log"
echo "results: scp 'azureuser@$IP:qualia-nodes/results-*.tgz' ."
