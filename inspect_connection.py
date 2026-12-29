"""Read-only local service checks; never print API credentials."""
import importlib.util
import json
import os
import requests
from pathlib import Path


def main():
    print("token_environment_available", bool(os.environ.get("LABEL_STUDIO_API_TOKEN")))
    print("tkinter_available", importlib.util.find_spec("tkinter") is not None)
    for port, path in [(8080, "/"), (8080, "/api/version/"), (8080, "/api/projects/"), (7870, "/health")]:
        try:
            response = requests.get(f"http://127.0.0.1:{port}{path}", timeout=5)
            print(json.dumps({"port": port, "path": path, "status": response.status_code,
                              "redirect_url": response.url, "kind": response.headers.get("content-type", "")}, ensure_ascii=False))
        except requests.RequestException as error:
            print(port, path, type(error).__name__)


if __name__ == "__main__":
    main()
