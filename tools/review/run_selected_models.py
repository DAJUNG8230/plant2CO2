"""Apply explicit checkpoint paths to an isolated review process, never deployment files."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from project_paths import configure_imports
configure_imports()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-config',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=2)
    args, remaining = parser.parse_known_args()
    import torch
    import inference
    from review_validation import main as validate
    torch.set_num_threads(args.threads)
    config=json.loads(args.model_config.read_text(encoding='utf-8-sig'))
    for name,row in config.items():
        inference.MODEL_CONFIG[name]['paths']=[Path(row['path'])]
    sys.argv=[sys.argv[0],*remaining,'--infer']
    validate()


if __name__=='__main__':
    main()
