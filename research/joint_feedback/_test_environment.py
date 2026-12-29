"""Portable CPU fixtures; tests never load a private runtime or claim real resources."""
import atexit,json,os,tempfile
from pathlib import Path
_root=None

def activate():
 global _root
 if _root is not None:return
 _root=tempfile.TemporaryDirectory(prefix='joint-feedback-tests-');atexit.register(_root.cleanup);base=Path(_root.name);work=base/'work'
 values=dict(H_WORK=work,G_OLD=base/'old_G',SV_OLD_O=base/'old_S2',P=base/'P',Y=base/'Y',H_LEASE_ROOT=base/'leases',H_POLICY_FILE=base/'policy.json',H_AGENTS_FILE=base/'AGENTS.md',H_TWO_CARD_QUOTA=base/'quota.json')
 os.environ.update({k:str(v) for k,v in values.items()});(work/'authorization').mkdir(parents=True);(work/'authorization/resources.json').write_text('[]');(base/'AGENTS.md').write_text('CPU synthetic tests only. No resource dispatch.\n');(base/'policy.json').write_text(json.dumps(dict(core_dynamic_dispatch_policy=dict(monitor_and_reschedule_interval_seconds=600))))
