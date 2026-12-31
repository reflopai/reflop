# SPDX-License-Identifier: Apache-2.0
"""Check that reflopd can serve a T4 GPU in a Modal Function."""
import os
import subprocess
import time

import modal

app = modal.App("reflop_check")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "openssh-client", "ca-certificates", "passwd")
    .run_commands(
        "curl -fsSL https://reflop.ai/install.sh -o /tmp/install.sh"
    )
    .run_commands(
        "REFLOP_INSTALL_DIR=/usr/local/bin "
        "sh /tmp/install.sh --server --version v0.9.7"
    )
    .run_commands("useradd -m -s /bin/sh reflop")
    .run_commands(
        "runuser -u reflop -- "
        "env HOME=/home/reflop "
        "reflopd runtime install --variant cu132"
    )
)

@app.function(gpu="T4", image=image, timeout=600)
def check():
    env = os.environ.copy()
    env["HOME"] = "/home/reflop"
    env["USER"] = "reflop"
    env["LOGNAME"] = "reflop"

    # Work around the NVIDIA driver library path issue on Modal (#432).
    subprocess.run(
        "cp -a /usr/local/nvidia/lib64/. /usr/lib/x86_64-linux-gnu/",
        shell=True, check=True,
    )

    log_path = "/tmp/reflopd.log"
    log = open(log_path, "w")

    server = subprocess.Popen(
        [
            "reflopd", "up",
            "--foreground",
            "--no-service",
            "--listen", "127.0.0.1:7460"
        ],
        user="reflop",
        group="reflop",
        cwd="/home/reflop",
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT
    )

    try:
        for _ in range(300):
            with open(log_path) as f:
                text = f.read()

            if "listening on 127.0.0.1:7460" in text:
                if server.poll() is not None:
                    raise RuntimeError("Server already exited")
                print("OK: reflopd is serving")
                break

            if server.poll() is not None:
                raise RuntimeError(
                    "reflopd stopped. See the log below."
                )

            time.sleep(1)

        else:
            raise RuntimeError(
                "reflopd startup timed out. See the log below."
            )
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()

        log.close()

        # Print the log before the Modal container disappears.
        with open(log_path) as f:
            for line in f:
                if "reflop1-" not in line:
                    print(line, end="")

@app.local_entrypoint()
def main():
    check.remote()
