"""Isolated NRE and Edge residents with one evolving policy per simulator."""

from jobs import *
import signal, subprocess as sp, tempfile, traceback
from concurrent.futures import ThreadPoolExecutor

code = Path(__file__).parent
ts = cases()
stage,unit=sys.argv[1:3]
tasks=js(O/'queue'/stage/(unit+'.json'))['tasks']
def stop(p):
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(12)
        except sp.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def episode(j, env, port, work):
    d = O / "native" / j["job"]
    with claim(d):
        if (d / "result.json").exists():
            return
        out = d / str(time.time_ns())
        out.mkdir()
        write(work / "current.json", dict(j, out=str(out)))
        write(
            out / "dispatch.json",
            dict(
                job=j["job"],
                worker=socket.gethostname(),
                lane=port,
                time=time.time(),
                block=j.get("block"),
                position=j.get("position"),
                action_offset=j.get("action_offset"),head=j["head"],
            ),
        )
        mark(d, j, j["mode"], "running", 0, 1)
        with (out / "wrapper.log").open("w") as log:
            proc = sp.Popen(
                ["bash", str(code / "episode.sh"), str(port), ts[j["case"]]],
                env=dict(env, A_DEST=str(out), TASK_KIND=stage),
                stdout=log,
                stderr=sp.STDOUT,
                start_new_session=True,
            )
            try:
                proc.wait()
            finally:
                stop(proc)
        logpath = out / "eval.log"
        logs = logpath.read_text(errors="replace") if logpath.exists() else ""
        fallback = int(any(x in logs for x in ["NAVSAFE_MODEL_FALLBACK", "ROUTE_FALLBACK"]))
        result = dict(j, fallback=fallback,rc=proc.returncode,attempt=out.name)
        metrics = out / "results/navsafe_metrics.json"
        if metrics.exists():
            m = js(metrics)
            state = m["status"]
            if state == "scored":
                t, v = m["termination"], m["metrics"]
                result.update(
                    success=int(v["success"]),
                    goal=int(t["reason"] == "goal_reached"),
                    termination=t["reason"],
                    contacts=t["collision_count"],
                    attributed=t["policy_attributed"],
                    terminal_frame=t["frame"],
                    comfort=v["comfort"],
                    DS=v["driving_score"],
                    route=m["driving_score_breakdown"]["route_completion_pct"],
                )
                state = "fallback" if fallback else "done"
        else:
            state = "error"
        result["status"] = state
        if state=='error':
            write(out/'attempt_result.json',result)
            write(d/'technical_error.json',dict(job=j['job'],attempt=out.name,rc=proc.returncode,reason='native runtime did not produce official metrics',time=time.time()))
        else:
            write(d/'result.json',result)
            if j['mode']=='cal':
                try:
                    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as ctl:
                        ctl.settimeout(300);ctl.connect(env['EDGE_SOCKET'])
                        ctl.sendall(b'{"request":"finish"}\n')
                        reply=json.loads(ctl.makefile('rb').readline())
                        if 'error' in reply:write(out/'post_error.json',reply)
                except Exception:traceback.print_exc()
        mark(d, j, j["mode"], state, result.get("terminal_frame", 0), 1)
        print(port, j["job"], state, flush=True)
        if state == "error":
            raise RuntimeError(j["job"])


def lane(port):
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    work=O/'services'/str(port)
    work.mkdir(parents=True,exist_ok=True)
    guard(work)
    procs=[]
    with tempfile.TemporaryDirectory(prefix="sv_") as tmp:
        env=dict(os.environ,NAVSAFE_NRE_HOME_SUFFIX='sv_'+str(port),
            NAVSAFE_NRE_MIN_FREE_MIB='19000',EDGE_SOCKET=tmp+'/edge',NAVSAFE_EVAL_SEED='0',
            A_PLUGIN=str(P.parent/'plugin'),CURRENT=str(work/'current.json'))
        def start(cmd,name):
            with (work/name).open('w') as log:
                procs.append(sp.Popen(cmd,env=env,cwd=P.parent,stdout=log,stderr=sp.STDOUT,start_new_session=True))
        try:
            with socket.socket() as s:s.bind(('127.0.0.1',port))
            start(['bash',os.environ['RENDERER'],'serve',gpu,str(port)],'renderer.log')
            start([sys.executable,'-u',str(code/'resident.py')],'model.log')
            end=time.time()+600
            while True:
                guard(work)
                if time.time()>end or any(p.poll()!=None for p in procs):raise RuntimeError('service startup')
                if Path(env['EDGE_SOCKET']).exists() and 'Serving on 127.0.0.1:' in (work/'renderer.log').read_text(errors='ignore'):
                    try:
                        with socket.create_connection(('127.0.0.1',port),timeout=1):break
                    except OSError:pass
                time.sleep(2)
            for j in tasks:
                guard(work)
                if not (O/'native'/j['job']/'result.json').exists():
                    if not ready(j['head']):raise RuntimeError('endpoint not published')
                    episode(j,env,port,work)
        finally:
            for p in procs:stop(p)
if __name__=='__main__':
    lease=authorize()
    if lease:
        if stage not in lease['nodes'] or 'native' not in lease['modes']:
            raise PermissionError('Stage outside worker grant')
        def deadline(*_):
            raise InterruptedError('End of worker lease')
        signal.signal(signal.SIGALRM,deadline)
        remaining=lease['until']-time.time()-90
        if remaining<=0:raise InterruptedError('Worker draining')
        signal.setitimer(signal.ITIMER_REAL,remaining)
    with claim(O/'blocks'/unit):
        lane(int(sys.argv[3]))
