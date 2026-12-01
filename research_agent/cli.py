import argparse

import uvicorn

from . import PROJECT_NAME
from .api import create_app
from .config import Settings


def main():
    parser = argparse.ArgumentParser(description=f"{PROJECT_NAME} 科研工作台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    settings = Settings()
    if args.host not in ("localhost", "127.0.0.1", "::1") and not settings.api_token.get_secret_value():
        parser.error("开放到局域网或公网前，请设置 RESEARCH_API_TOKEN，并使用 HTTPS 反向代理。")
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
