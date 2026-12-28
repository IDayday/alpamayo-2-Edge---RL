"""Read-only progress and dependency entry point."""
import os,json,sys
from pathlib import Path
p=Path(os.environ['G_WORK'])/'status.json'
if __name__=='__main__':
 if p.exists():print(p.read_text())
 else:print(json.dumps(dict(ready=['INDEX','SIM','LEARN'],training_allowed=False)))
