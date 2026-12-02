from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

from ci_maintainer import environment  # noqa: F401

with_distributed_teardown(main)()
