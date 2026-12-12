set -eu
mode=$1 source=$2 store=$3 output=$4
shift 4

mount -t tmpfs -o mode=0755,nodev,nosuid tmpfs /media
mkdir /media/source /media/store /media/job
mount --bind "$source" /media/source
mount -o remount,bind,ro /media/source
mount --bind "$store" /media/store
mount --bind "$output" /media/job

if [ "$mode" = prepare ]; then
    task=$1 uid=$2 gid=$3
    shift 3
    mkdir /media/build
    cp -a -- "$task/B" "$task/task.json" "$task/lock.txt" "$task/.python-version" /media/build/
    chown -hR "$uid:$gid" /media/build
    cd /media/source/ci_maintainer
    umask 022
    exec setpriv --reuid="$uid" --regid="$gid" --clear-groups --no-new-privs "$@"
fi

mount -o remount,bind,ro /media/store
mount -t tmpfs -o mode=1777,nodev,nosuid tmpfs /tmp
mount -t tmpfs -o mode=1777,nodev,nosuid tmpfs /var/tmp
mount -t tmpfs -o mode=1777,nodev,nosuid tmpfs /dev/shm
case "$store" in
    /tmp/*|/var/tmp/*|/dev/shm/*)
        mkdir -p "$store"
        mount --bind /media/store "$store"
        mount -o remount,bind,ro "$store"
        ;;
esac
cd /media/source
exec "$@"
