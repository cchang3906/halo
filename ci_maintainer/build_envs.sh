set -e
for task in "$1"/*/; do
  task=${task%/}
  [ -x "$task/env/bin/python" ] && continue
  uv venv --python "$(cat "$task/.python-version")" "$task/env"
  uv pip install --python "$task/env/bin/python" -r "$task/lock.txt"
done
