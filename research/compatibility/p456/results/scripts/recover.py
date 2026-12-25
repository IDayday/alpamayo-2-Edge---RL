"""Replace only an exited renderer while run_bundle_eval is still waiting for its port."""

from jobs import *

sys.path.insert(0, str(Path(__file__).parent))
from native import stop, sp

authorize()
port, job = sys.argv[1:]
gpu = os.environ["CUDA_VISIBLE_DEVICES"]
d = O / "native" / job
work = O / "services" / port
while True:
    guard(d)
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", int(port)))
        except OSError:
            time.sleep(3)
            continue
        break
with (work / "renderer-recovery.log").open("w") as log:
    p = sp.Popen(
        ["bash", "renderer.sh", "serve", gpu, port],
        cwd=P.parent,
        start_new_session=True,
        env=dict(
            os.environ, NAVSAFE_NRE_HOME_SUFFIX="p456_" + port, NAVSAFE_NRE_MIN_FREE_MIB="19000"
        ),
        stdout=log,
        stderr=sp.STDOUT,
    )
    try:
        while not (d / "result.json").exists():
            guard(d)
            if p.poll() is not None:
                raise RuntimeError("renderer stopped")
            time.sleep(3)
    finally:
        stop(p)
