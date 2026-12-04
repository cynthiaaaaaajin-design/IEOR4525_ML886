"""Run the feature notebook's code cells using its repository-relative paths."""

import json
import os
from pathlib import Path


def main():
    project_dir = Path(__file__).resolve().parent
    os.chdir(project_dir)
    notebook = json.loads((project_dir / "nyc_taxi_features.ipynb").read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__", "display": print}
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            exec(compile(source, f"nyc_taxi_features.ipynb:cell-{index}", "exec"), namespace)


if __name__ == "__main__":
    main()
