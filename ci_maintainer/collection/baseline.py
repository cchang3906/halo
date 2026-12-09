import gzip
import hashlib
import io
import tarfile


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"baseline edit requires a unique preimage: {before!r}")
    return source.replace(before, after, 1)


def repair_branch_tests(source):
    source = replace_once(
        source,
        "    pull.base.ref = base_ref\n    return pull",
        "    pull.base.ref = base_ref\n    return pull\n\n\n"
        "def _unprotected_branch(name: str) -> MagicMock:\n"
        '    branch = MagicMock(name=f"branch-{name}")\n'
        "    branch.name = name\n"
        "    branch.protected = False\n"
        "    return branch",
    )
    for pulls in (
        "        fake_repo.get_pulls = MagicMock(return_value=[])\n"
        '        fake_ref = MagicMock(name="git-ref")',
        "        fake_repo.get_pulls = MagicMock(\n"
        '            return_value=[_fake_pull(number=42, head_ref="stale")]',
    ):
        before = "        fake_repo = _FakeRepo()\n" + pulls
        after = (
            "        fake_repo = _FakeRepo()\n"
            '        fake_repo.get_branch = MagicMock(return_value=_unprotected_branch("stale"))\n'
            + pulls
        )
        source = replace_once(source, before, after)
    source = replace_once(
        source,
        "        fake_repo.get_pulls = MagicMock(return_value=[])\n"
        "        fake_repo.get_git_ref = MagicMock(\n"
        '            side_effect=UnknownObjectException(404, data={"message": "Not Found"})\n'
        "        )",
        "        fake_repo.get_branch = MagicMock(\n"
        '            side_effect=UnknownObjectException(404, data={"message": "Not Found"})\n'
        "        )\n"
        "        fake_repo.get_pulls = MagicMock(return_value=[])\n"
        "        fake_repo.get_git_ref = MagicMock()",
    )
    source = replace_once(
        source,
        "        assert resp.json() == {\n"
        '            "full_name": "acme/widget",\n'
        '            "branch": "stale",\n'
        '            "deleted": True,\n'
        "        }",
        '        assert resp.json() == {"deleted": True, "branch": "stale"}',
    )
    return replace_once(
        source,
        '        assert entries[0].action == "delete_branch"\n'
        '        assert entries[0].key == "acme/widget"',
        '        assert entries[0].action == "delete_branch"\n'
        '        assert entries[0].key == "acme/widget#stale"',
    )


def repair_streamer_test(source):
    source = replace_once(source, "import time\n", "import time\nfrom types import SimpleNamespace\n")
    source = replace_once(
        source,
        "from mirror_crystal.autonomous_streamer import AutonomousDatasetStreamer",
        "from mirror_crystal.autonomous_streamer import (\n"
        "    AutonomousDatasetStreamer,\n"
        "    LeanMathlibStreamGenerator,\n"
        "    VerifiedRepoStreamGenerator,\n"
        ")",
    )
    return replace_once(
        source,
        "def test_streamer_pulse_and_flush():",
        "def test_streamer_pulse_and_flush(monkeypatch):\n"
        "    sources = iter((LeanMathlibStreamGenerator.generate_candidates,\n"
        "                    VerifiedRepoStreamGenerator.generate_candidates))\n"
        "    monkeypatch.setattr(\n"
        '        "mirror_crystal.autonomous_streamer.random", SimpleNamespace(choice=lambda _: next(sources))\n'
        "    )",
    )


def repair_nonfinite_test(source):
    return replace_once(
        source,
        '    assert EpistemicTierPolicy.classify(float("inf"), "direct_crystal_lock", False) == "moderate_confidence"',
        '    assert EpistemicTierPolicy.classify(float("inf"), "direct_crystal_lock", False) == "honest_abstain"',
    )


REPAIRS = {
    "damien-robotsix__robotsix-central-deploy-861": (
        "75e225de9c9f9d338fa71fb3128412c233ed9c83ea9af0d40839ac2873bc9231",
        {"B/tests/lifecycle/routers/test_chat_github_repos.py": repair_branch_tests},
    ),
    "realahmad07__mirror-7-19": (
        "53ab87114895f18ddd3dc7b1365ae495912ac1682cf3c9c4117ebe66ba260921",
        {
            "B/mirror_crystal/tests/test_autonomous_streamer.py": repair_streamer_test,
            "B/mirror_crystal/tests/test_epistemic_policy.py": repair_nonfinite_test,
        },
    ),
}


def repaired_archives(packet_dir):
    packets = {}
    for key, (expected, edits) in REPAIRS.items():
        original = (packet_dir / f"{key}.tgz").read_bytes()
        if hashlib.sha256(original).hexdigest() != expected:
            raise ValueError(f"baseline repair requires the frozen archive for {key}")
        output = io.BytesIO()
        with (
            tarfile.open(fileobj=io.BytesIO(original), mode="r:gz") as source,
            gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as compressed,
            tarfile.open(fileobj=compressed, mode="w") as repaired,
        ):
            applied = set()
            for member in source:
                contents = source.extractfile(member) if member.isfile() else None
                if member.name in edits:
                    data = edits[member.name](contents.read().decode()).encode()
                    member.size = len(data)
                    contents = io.BytesIO(data)
                    applied.add(member.name)
                repaired.addfile(member, contents)
            if applied != edits.keys():
                raise ValueError(f"baseline repair is missing a test file for {key}")
        packets[key] = output.getvalue()
    return packets
