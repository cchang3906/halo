import io
import json
import os
import sys
from pathlib import Path

from ci_maintainer.collection.protocol import encoded, write_json

HF_MINUTE_NUSD = 16_667_000
MODAL_SECOND_NUSD = 16 * 13_100 + 32 * 2_220
MODAL_NONPREEMPTIBLE_MULTIPLIER = 3
MODAL_OVERHEAD_SECONDS = 25
COMMAND = "umask 077; chmod 700 /root; exec python3 -B -u /root/trial/input/prepare.py"
HF_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODAL_IMAGE = "im-2Dk7uKmcI4hjwfxzmTl4lp"
MODAL_TERMINAL = {"SUCCESS", "FAILURE", "INIT_FAILURE", "TERMINATED", "TIMEOUT"}


def claim(state, plan):
    with (state / "submission.json").open("xb") as stream:
        stream.write(encoded({"group": plan["group"], "runner_kind": plan["runner_kind"],
                              "nebius_cap_nusd": plan["nebius_cap_nusd"], "timeout_seconds": plan["timeout_seconds"]}))


def credentials(repo):
    from dotenv import dotenv_values

    return {**dotenv_values(repo.parent / ".env", interpolate=False), **os.environ}


def stage_hf(state, bucket, plan, files, secrets, *, submit):
    from huggingface_hub import HfApi, Volume

    api = HfApi(token=secrets["HF_TOKEN"])
    group = plan["group"]
    if api.bucket_info(bucket).private is not True or list(api.list_jobs(labels={"experiment": group})):
        raise ValueError("a private bucket and a fresh HF job are required")
    price = next(item for item in api.list_jobs_hardware() if item.name == "cpu-xl")
    rate = price.unit_cost_micro_usd * 1000
    if price.accelerator is not None or price.unit_label != "minute" or not 0 < rate <= HF_MINUTE_NUSD:
        raise ValueError("HF cpu-xl price exceeds the prepared cap")
    prefix = "deepseek-collection/" + group
    api.batch_bucket_files(bucket, add=[(body, f"{prefix}/input/{name}") for name, body in files.items()])
    if not submit:
        return None
    claim(state, plan)
    job = api.run_job(image=HF_IMAGE, command=["bash", "-ec", COMMAND], flavor="cpu-xl", attempts=1,
                      timeout=f"{plan['timeout_seconds'] // 60}m", name=group, labels={"experiment": group},
                      env={"TZ": "UTC"}, secrets=secrets,
                      volumes=[Volume(type="bucket", source=bucket, path=prefix, mount_path="/root/trial")])
    return {"id": job.id, "group": group, "bucket": bucket, "prefix": prefix, "minute_nusd": rate}


def launch_modal(state, plan, files, secrets):
    if sys.version_info[:2] != (3, 12):
        raise ValueError("Modal collection requires local Python 3.12 to match the image")
    import modal

    group = plan["group"]
    volume = modal.Volume.from_name(group, create_if_missing=True)
    with volume.batch_upload(force=False) as upload:
        for name, value in files.items():
            upload.put_file(value if isinstance(value, Path) else io.BytesIO(value), f"input/{name}")
    app = modal.App(group)

    @app.function(name="collect", image=modal.Image.from_id(MODAL_IMAGE), serialized=True,
                  secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_dict(secrets)],
                  volumes={"/root/trial": volume}, env={"TZ": "UTC"},
                  cpu=(16, 16), memory=(24576, 32768), timeout=plan["timeout_seconds"], max_containers=1,
                  scaledown_window=2, retries=0, nonpreemptible=plan.get("nonpreemptible", False))
    def collect(group_name, command):
        import subprocess

        import modal

        claims = modal.Dict.from_name("ci-deepseek-collection-dispatch", create_if_missing=True)
        if not claims.put(group_name, True, skip_if_exists=True):
            raise RuntimeError("this collection was already dispatched")
        try:
            subprocess.run(["bash", "-ec", command], check=True)
        finally:
            modal.Volume.from_name(group_name).commit()

    claim(state, plan)
    with modal.enable_output(), app.run(detach=True):
        call = collect.spawn(group, COMMAND)
        return {"id": call.object_id, "group": group, "volume": group, "app_id": app.app_id}


def launch(state, repo, bucket, plan, files, *, stage_only=False):
    if plan["runner_kind"] == "hf-job" and not bucket:
        raise ValueError("supply --bucket or CI_MAINTAINER_BUCKET before staging a Hugging Face job")
    if (state / "submission.json").exists():
        raise ValueError("a submission for this collection already exists")
    values = credentials(repo)
    secrets = {"BASETEN_API_KEY": values["BASETEN_API_KEY"]}
    write_json(state / "plan.json", plan)
    if plan["runner_kind"] == "hf-job":
        secrets["HF_TOKEN"] = values["HF_TOKEN"]
        job = stage_hf(state, bucket, plan, files, secrets, submit=not stage_only)
    elif plan["runner_kind"] == "modal-cpu":
        if stage_only:
            raise ValueError("staging without submission is available on HF only")
        job = launch_modal(state, plan, files, secrets)
    else:
        raise ValueError("unknown collection host")
    if job is not None:
        write_json(state / "job.json", job)
        print(json.dumps({"group": job["group"], "job_id": job["id"]}))
    else:
        print(json.dumps({"group": plan["group"], "staged": True}))


def output_path(folder, name):
    dest = (folder / name).resolve()
    if not dest.is_relative_to(folder.resolve()):
        raise ValueError("unexpected remote result path")
    dest.parent.mkdir(exist_ok=True, parents=True)
    return dest


def terminal_modal_pull(state):
    if not (state / "meter.json").is_file() or not (state / "job.json").is_file():
        return False
    job = json.loads((state / "job.json").read_bytes())
    meter = json.loads((state / "meter.json").read_bytes())
    return (meter.get("id") == job["id"] and meter.get("group") == job["group"]
            and meter.get("status") in MODAL_TERMINAL
            and meter.get("session_archives") == sorted(p.name for p in (state / "results/deepseek").glob("*.json.gz")))


def pull(state, repo, bucket, *, status_only=False):
    plan = json.loads((state / "plan.json").read_bytes())
    job = json.loads((state / "job.json").read_bytes())
    if plan["group"] != job["group"]:
        raise ValueError("job and plan disagree")
    out = state / "results"
    out.mkdir(exist_ok=True)
    if plan["runner_kind"] == "hf-job":
        from huggingface_hub import HfApi

        api = HfApi(token=credentials(repo)["HF_TOKEN"])
        if bucket is None:
            bucket = job["bucket"]
        if bucket != job["bucket"] or api.bucket_info(bucket).private is not True:
            raise ValueError("trial result bucket differs")
        info = api.inspect_job(job_id=job["id"])
        if status_only:
            print(json.dumps({"id": job["id"], "status": info.status.stage}))
            return
        if not info.finished_at or not info.started_at:
            raise ValueError("a terminal HF job receipt is not available yet")
        prefix = job["prefix"] + "/out/"
        downloads = [(entry, output_path(out, entry.path.removeprefix(prefix)))
                     for entry in api.list_bucket_tree(bucket, prefix.rstrip("/"), recursive=True)
                     if hasattr(entry, "size") and entry.path.startswith(prefix)]
        api.download_bucket_files(bucket, downloads, raise_on_missing_files=True)
        detail = (info.status.message or "").lower()
        meter = {"group": job["group"], "id": job["id"], "status": info.status.stage,
                     "timed_out": any(word in detail for word in ("time limit", "timed out", "timeout", "deadline exceeded")),
                     "running_seconds": info.durations.running_secs if info.durations else None,
                     "started_at": info.started_at.isoformat(),
                     "finished_at": info.finished_at.isoformat(), "minute_nusd": job["minute_nusd"]}
        write_json(state / "meter.json", meter)
    else:
        import modal
        from modal.volume import FileEntryType

        graph = modal.FunctionCall.from_id(job["id"]).get_call_graph()
        if status_only:
            print(json.dumps({"id": job["id"], "call_graph": str(graph)}))
            return
        statuses = [node.status.name for node in graph if node.function_call_id == job["id"]]
        volume = modal.Volume.from_name(job["volume"])
        archives = []
        for entry in volume.iterdir("out", recursive=True):
            if entry.type == FileEntryType.FILE and entry.path.startswith("out/"):
                dest = output_path(out, entry.path.removeprefix("out/"))
                with dest.open("wb") as stream:
                    volume.read_file_into_fileobj(entry.path, stream)
                if dest.parent == out.resolve() / "deepseek" and dest.name.endswith(".json.gz"):
                    archives.append(dest.name)
        if len(statuses) != 1 or statuses[0] not in MODAL_TERMINAL:
            raise ValueError("a terminal Modal call receipt is not available yet")
        write_json(state / "meter.json", {"group": job["group"], "id": job["id"], "status": statuses[0],
                                         "session_archives": sorted(archives)})
    print(json.dumps({"group": job["group"], "results": str(out)}))
