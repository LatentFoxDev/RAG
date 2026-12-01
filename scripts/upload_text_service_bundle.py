"""Upload one prepared source bundle to a new personal GPFS directory via SFTP."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import posixpath
from pathlib import Path


def main():
    import paramiko

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--remote-dir", required=True)
    args = parser.parse_args()
    remote_dir = posixpath.normpath(args.remote_dir)
    if (
        not remote_dir.startswith("/aiarena/gpfs/ResearchAgent-text-reranker-")
        or "/../" in f"/{args.remote_dir.strip('/')}/"
        or not args.source.is_file()
    ):
        raise ValueError("仅允许上传到明确指定的新个人 GPFS 文字重排目录")
    password = getpass.getpass("SSH 密码：")
    client = paramiko.SSHClient()
    client.load_host_keys(str(Path.home() / ".ssh" / "known_hosts"))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(
        args.host,
        port=args.port,
        username=args.user,
        password=password,
        look_for_keys=False,
        allow_agent=False,
        timeout=20,
    )
    password = None
    local_hash = hashlib.sha256(args.source.read_bytes()).hexdigest()
    with client.open_sftp() as sftp:
        sftp.mkdir(remote_dir, mode=0o700)
        remote = posixpath.join(remote_dir, "source.tar.gz")
        with args.source.open("rb") as source, sftp.open(remote, "wx") as target:
            while block := source.read(1024 * 1024):
                target.write(block)
        value = hashlib.sha256()
        with sftp.open(remote, "rb") as source:
            while block := source.read(1024 * 1024):
                value.update(block)
        if value.hexdigest() != local_hash:
            raise RuntimeError("上传文件哈希不一致，停止部署")
    client.close()
    print(f"source bundle uploaded and verified: sha256={local_hash}")


if __name__ == "__main__":
    main()
