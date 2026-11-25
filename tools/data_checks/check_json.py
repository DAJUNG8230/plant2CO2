
# Resolve shared imports from the project root after directory classification.
import sys as _sys
import os as _os
from pathlib import Path as _Path
_project_root = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
_sys.path.insert(0, str(_project_root))
from project_paths import PROJECT_ROOT, checkpoint_path, configure_imports
configure_imports()
if __name__ == "__main__":
    _os.chdir(PROJECT_ROOT)
import json

with open('data/annotations/export.json', "r", encoding="utf-8") as f:
    data = json.load(f)

print("Total tasks:", len(data))

labels = set()
for task in data:
    for annotation in task.get("annotations", []):
        for result in annotation.get("result", []):
            if result.get("type") == "brushlabels":
                labels.update(result.get("value", {}).get("brushlabels", []))

print("Labels:")
for label in sorted(labels):
    print("-", label)

print("\nFirst image data:")
if data:
    print(data[0].get("data"))
