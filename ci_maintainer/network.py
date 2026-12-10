import fcntl
import ipaddress
import os
import re
import shutil
import subprocess
from pathlib import Path

_PROXY = "http://127.0.0.1:9"
_LOOPBACK = "localhost,127.0.0.1,::1"
ISOLATED_ENV = {
    "NO_PROXY": _LOOPBACK,
    "no_proxy": _LOOPBACK,
    "PIP_NO_INDEX": "1",
    "UV_OFFLINE": "1",
    "GIT_ALLOW_PROTOCOL": "file",
    "HF_HUB_OFFLINE": "1",
    "AWS_EC2_METADATA_DISABLED": "true",
}
OFFLINE_ENV = {
    **ISOLATED_ENV,
    "HTTP_PROXY": _PROXY,
    "HTTPS_PROXY": _PROXY,
    "ALL_PROXY": _PROXY,
    "http_proxy": _PROXY,
    "https_proxy": _PROXY,
    "all_proxy": _PROXY,
}
_INET = re.compile(r"\{sa_family=AF_INET6?\b[^}]*\}?")
_ADDRESS = re.compile(r'(?:sin_addr=inet_addr\("|inet_pton\(AF_INET6, ")([^"]+)"')
_COMPLETE = re.compile(r"^(\d+)\s+--- SIGUSR1 \{si_signo=SIGUSR1, si_code=SI_USER, si_pid=\1, si_uid=0\} ---$")
_DENIED = re.compile(r"\)\s+= -1 (?:EACCES|EPERM|ENETUNREACH|EHOSTUNREACH|ECONNREFUSED|EAFNOSUPPORT|EADDRNOTAVAIL)(?: \([^()\n]*\))?$")
_UDP_CONNECT = re.compile(r"\d+\s+connect\(\d+<UDP(?:v6)?:")
_UDP_PEER = re.compile(r"\d+\s+send(?:to|msg|mmsg)\(\d+<UDP(?:v6)?:\[[^>]*->\[?([^\]\[>]+?)\]?:(\d+)\]>")


def host_resolvers():
    try:
        lines = Path("/etc/resolv.conf").read_text().splitlines()
    except OSError:
        return set()
    return {parts[1] for line in lines if (parts := line.split()) and parts[0] == "nameserver" and len(parts) >= 2}


def install_strace():
    if os.geteuid() != 0:
        raise RuntimeError("monitored CI maintainer training needs root to trace the unprivileged sandbox")
    if shutil.which("strace"):
        return
    with Path("/run/halo-ci-strace-install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not shutil.which("strace"):
            subprocess.run(["/usr/bin/apt-get", "update", "-qq"], check=True)
            subprocess.run(
                ["/usr/bin/apt-get", "install", "-y", "-qq", "strace"],
                env=dict(os.environ, DEBIAN_FRONTEND="noninteractive"),
                check=True,
            )


class NetworkTrace:
    def __init__(self):
        self.destinations = set()
        self.private_services = set()
        self.resolvers = host_resolvers()
        self.commands = 0
        self.missing = False

    @staticmethod
    def wrap(strace, path, argv):
        return [
            strace,
            "--seccomp-bpf",
            "-f",
            "-qq",
            "-v",
            "-yy",
            "--kill-on-exit",
            "-e",
            "trace=connect,sendto,sendmsg,sendmmsg",
            "-o",
            str(path),
            "/bin/sh",
            "-c",
            'trap : USR1; "$@"; status=$?; kill -USR1 "$$"; exit "$status"',
            "ci-trace",
            *argv,
        ]

    def classify(self, address, line, dns):
        address = ipaddress.ip_address(address)
        address = getattr(address, "ipv4_mapped", None) or address
        if dns and str(address) in self.resolvers:
            return
        if address.is_global and not address.is_multicast:
            self.destinations.add(str(address))
        elif not (address.is_loopback or address.is_unspecified or address.is_multicast or _DENIED.search(line)
                  or _UDP_CONNECT.match(line)):
            self.private_services.add(str(address))

    def record(self, path, tracer_ok):
        self.commands += 1
        complete = False
        try:
            with path.open(encoding="utf-8") as trace:
                for line in trace:
                    complete |= bool(_COMPLETE.fullmatch(line.rstrip("\n")))
                    tracer_ok &= line.endswith("\n")
                    for sockaddr in _INET.findall(line):
                        match = _ADDRESS.search(sockaddr)
                        if match is None or not sockaddr.endswith("}"):
                            tracer_ok = False
                            continue
                        self.classify(match[1], line, "port=htons(53)" in sockaddr)
                    if peer := _UDP_PEER.match(line):
                        self.classify(peer[1], line, peer[2] == "53")
        except (OSError, ValueError):
            tracer_ok = False
        self.missing |= not (tracer_ok and complete)
        if self.private_services:
            from halo.environments.sandbox.results import SandboxInfraError
            raise SandboxInfraError("private-service guard: " + ", ".join(sorted(self.private_services)))
