"""Real loopback HTTP benchmark, deterministic synthetic request mix; no live customers."""
import argparse,concurrent.futures,json,os,platform,socket,subprocess,sys,time
from contextlib import contextmanager
from pathlib import Path
import httpx,numpy as np
from serving.registry import Registry

@contextmanager
def server(artifacts):
    with socket.socket() as s:s.bind(("127.0.0.1",0));port=s.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    env={**os.environ,"PRISM_ARTIFACT_DIR":str(Path(artifacts).resolve()),"PRISM_MODEL_VERSION":"reference-v1"}
    proc=subprocess.Popen([sys.executable,"-m","uvicorn","serving.api:app","--host","127.0.0.1","--port",str(port),"--no-access-log"],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    try:
        for _ in range(100):
            if proc.poll() is not None:raise RuntimeError(proc.stderr.read().decode())
            try:
                if httpx.get(url+"/health",timeout=1,trust_env=False).status_code==200:break
            except httpx.HTTPError:pass
            time.sleep(.1)
        else:raise RuntimeError("API not ready")
        yield url
    finally:
        proc.terminate()
        try:proc.wait(5)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()

def request_mix(users,n=640,seed=81):
    rng=np.random.default_rng(seed);ids=rng.choice(users,n,replace=True)
    ids[:n//10]=int(max(users))+1000
    rng.shuffle(ids)
    k=rng.choice([5,10,20],size=n,p=[.2,.6,.2])
    return [(int(u),int(v)) for u,v in zip(ids,k)]

def run_load(url,mix,concurrency,repeat):
    clients=[httpx.Client(base_url=url,timeout=10,trust_env=False) for _ in range(concurrency)]
    try:
        for c in clients:
            for u,k in mix[:5]:c.get(f"/v1/recommend/{u}",params={"k":k}).raise_for_status()
        def worker(c,chunk):
            times=[];errors=0
            for u,k in chunk:
                start=time.perf_counter()
                try:
                    response=c.get(f"/v1/recommend/{u}",params={"k":k})
                    valid=response.status_code==200 and len(response.json()["recommendations"])==k
                except (httpx.HTTPError,ValueError,KeyError):valid=False
                times.append((time.perf_counter()-start)*1000);errors+=not valid
            return times,errors
        start=time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            results=list(pool.map(worker,clients,[mix[i::concurrency] for i in range(concurrency)]))
        elapsed=time.perf_counter()-start
        times=np.concatenate([r[0] for r in results]);errors=sum(r[1] for r in results)
        return times,{"repeat":repeat,"requests":len(mix),"errors":int(errors),"seconds":elapsed,
                      "requests_per_second":len(mix)/elapsed}
    finally:
        for c in clients:c.close()

def benchmark(artifacts):
    r=Registry(artifacts);mix=request_mix(r.user_ids);load=[]
    with server(artifacts) as url:
        for concurrency in (1,4,16):
            samples=[];runs=[]
            for repeat in range(1,4):
                times,run=run_load(url,mix,concurrency,repeat);samples.extend(times.tolist());runs.append(run)
            a=np.array(samples)
            row={"concurrency":concurrency,"requests":sum(r["requests"] for r in runs),"errors":sum(r["errors"] for r in runs),
                 "throughput_rps":sum(r["requests"] for r in runs)/sum(r["seconds"] for r in runs),"p50_ms":float(np.percentile(a,50)),
                 "p95_ms":float(np.percentile(a,95)),"p99_ms":float(np.percentile(a,99)),"repeats":runs}
            load.append(row);print(row,flush=True)
        with httpx.Client(base_url=url,trust_env=False) as c:normal=c.get("/v1/metrics").json()
    with server(artifacts) as url:
        with httpx.Client(base_url=url,trust_env=False) as c:
            for j in range(100):
                u=int(r.user_ids[j%len(r.user_ids)]) if j<65 else int(max(r.user_ids))+1000
                k=7 if j>=95 else 10
                response=c.get(f"/v1/recommend/{u}",params={"k":k})
                assert response.status_code==(422 if k==7 else 200)
            stress=c.get("/v1/metrics").json()
    return {"synthetic_workload":True,"transport":"Actual HTTP/1.1 loopback, uvicorn single worker, warm cached slate lookup",
            "environment":{"python":platform.python_version(),"platform":platform.platform(),"logical_cpus":os.cpu_count(),
                           "numpy":np.__version__,"httpx":httpx.__version__},
            "artifact":r.manifest,"request_mix":{"seed":81,"requests_per_repeat":len(mix),"cold_users":64,"k_values":[5,10,20]},
            "results":load,"normal_monitor":normal,"stress_monitor":stress}

def main():
    p=argparse.ArgumentParser();p.add_argument("--artifacts",default="artifacts");p.add_argument("--output",default="docs/phase8.json");a=p.parse_args()
    d=benchmark(a.artifacts);Path(a.output).write_text(json.dumps(d,indent=2)+"\n")
    if any(r["errors"] for r in d["results"]):raise SystemExit("Unexpected HTTP errors")
if __name__=="__main__":main()
