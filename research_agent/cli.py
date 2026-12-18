import argparse
import threading
from contextlib import contextmanager
from pathlib import Path

import uvicorn
from pydantic import SecretStr

from . import PROJECT_NAME
from .api import create_app
from .config import Settings


@contextmanager
def local_embeddings(settings, directory, port):
    """让本地向量服务和视觉检索共用一份 PyTorch 运行时。"""
    if directory is None:
        yield settings
        return
    from .local_embeddings import LONG_MODEL_ID, create_server, load_model

    with create_server(port, load_model(directory, threads=4)) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield settings.model_copy(
                update={
                    "embedding_base_url": f"http://127.0.0.1:{server.server_port}/v1",
                    "embedding_model": LONG_MODEL_ID,
                    "embedding_api_key": SecretStr(""),
                }
            )
        finally:
            server.shutdown()
            worker.join()


def main():
    parser = argparse.ArgumentParser(description=f"{PROJECT_NAME} 科研工作台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--local-embedding-dir", type=Path)
    parser.add_argument("--embedding-port", type=int, default=8910)
    args = parser.parse_args()
    settings = Settings()
    if args.host not in ("localhost", "127.0.0.1", "::1") and not settings.api_token.get_secret_value():
        parser.error("开放到局域网或公网前，请设置 RESEARCH_API_TOKEN，并使用 HTTPS 反向代理。")
    if args.local_embedding_dir and (
        args.port == args.embedding_port or not 1 <= args.embedding_port <= 65535
    ):
        parser.error("本地向量端口必须有效且与工作台端口不同。")
    with local_embeddings(settings, args.local_embedding_dir, args.embedding_port) as configured:
        uvicorn.run(create_app(configured), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
