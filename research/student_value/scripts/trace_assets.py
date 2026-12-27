"""Get just the requested local WorldEngine layers from existing indexed assets."""
from concurrent.futures import ThreadPoolExecutor
import csv, os, sys, json, fcntl, tarfile, shutil
from pathlib import Path

root = Path(os.environ['TRACE_ROOT'])
factory = Path(os.environ['TRACE_FACTORY'])
local = root / 'local'
index = local / 'archive_sources.json'
sys.path.insert(0, str(factory / 'deps'))
import indexed_gzip


def register():
    """Generate only a private mapping of task keys to existing archive offsets."""
    with (root / 'lists/navsafe_edits_300.csv').open(encoding='utf-8-sig', newline='') as f:
        keys = {r['unit']: r['task_id'] for r in csv.DictReader(f)}
    existing = {}
    if os.environ.get('TRACE_UNPACKED_CSV'):
        with open(os.environ['TRACE_UNPACKED_CSV'], newline='') as f:
            existing = {r['scene_id']: r['asset_dir'] for r in csv.DictReader(f)
                        if r['scene_id'] in keys}
    local.mkdir(exist_ok=True, mode=0o700)
    found = {}
    for file in sorted((factory / 'parts').glob('*/inventory.json')):
        inv = json.loads(file.read_text())
        for u, r in inv['scenes'].items():
            if u in keys:
                found[keys[u]] = dict(unit=u, archive=inv['archive'],
                    index=str(file.parent / 'archive.gzidx'), offset=r['offset'],
                    size=r['size'], unpacked=existing.get(u),
                    part_cache=str(file.parent / (u+'.ckpt')))
    temp = index.with_suffix(f'.{os.getpid()}.writing')
    temp.write_text(json.dumps(found, indent=1))
    temp.replace(index)


def indexed_sources():
    if not index.exists():
        with (root / 'trace_assets.lock').open('a') as fp:
            fcntl.flock(fp, fcntl.LOCK_EX)
            if not index.exists():
                register()
    return json.loads(index.read_text())

MAPS = ("road_height_map/road_height_map.npy", "road_height_map/sim2.json")


def copy(layer, stream, count=None):
    layer.parent.mkdir(exist_ok=True, parents=True)
    temp = layer.with_suffix(layer.suffix + ".partial")
    with temp.open("wb") as fp:
        if count is None:
            shutil.copyfileobj(stream, fp)
        else:
            while count:
                data = stream.read(min(count, 4 << 20))
                if not data:
                    raise EOFError("WorldEngine asset interrupted")
                fp.write(data)
                count -= len(data)
    temp.replace(layer)


def materialize(task, maps_only=False, sources=None):
    row = (indexed_sources() if sources is None else sources)[task]
    unit = row['unit']
    base = Path(os.environ['WE_ASSETS']) / 'navtrain/assets' / unit
    base.mkdir(exist_ok=True, parents=True)
    with (base / "materialize.lock").open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        background = 'background/' + unit + '.ckpt'
        layers = [*MAPS] if maps_only else [background, *MAPS]
        missing = set()
        for item in layers:
            file = base / item
            if file.exists():
                continue
            file.parent.mkdir(parents=True, exist_ok=True)
            candidates = []
            if row['unpacked']:
                candidates.append(Path(row['unpacked']) / item)
            if item == background:
                candidates.append(Path(row['part_cache']))
            for candidate in candidates:
                if candidate.exists():
                    file.symlink_to(candidate)
                    break
            else:
                missing.add(item)
        if not missing:
            return
        with indexed_gzip.IndexedGzipFile(row['archive'], index_file=row['index']) as z:
            if background in missing:
                z.seek(row['offset'])
                copy(base / background, z, row['size'])
                missing.remove(background)
            if missing:
                z.seek(row['offset'] + ((row['size']+511)//512)*512)
                prefix = "navtrain/assets/" + unit + "/"
                with tarfile.open(fileobj=z, mode='r:') as archive:
                    for member in archive:
                        if not member.name.startswith(prefix):
                            break
                        item = member.name[len(prefix):]
                        if item in missing and member.isfile():
                            with archive.extractfile(member) as raw:
                                copy(base / item, raw)
                            missing.remove(item)
                            if not missing:
                                break
        if missing:
            raise LookupError(f"Layers missing following the background of {task}: {missing}")


if __name__ == '__main__':
    os.umask(0o077)
    if sys.argv[1:] == ['--maps']:
        sources = indexed_sources()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(lambda task: materialize(task, True, sources), sources):
                pass
        print("WorldEngine map layers registered for", len(sources), "edits")
    elif len(sys.argv) < 2:
        raise SystemExit("Provide TRACE task keys or --maps")
    else:
        for key in sys.argv[1:]:
            materialize(key)
