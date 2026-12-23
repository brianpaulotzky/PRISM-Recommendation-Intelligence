"""Local serving demonstration. Bind to loopback unless protected by a gateway."""
import os,threading,time
from collections import deque
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI,HTTPException,Query,Request
from serving.registry import Registry,KS,REFERENCE

class Monitor:
    def __init__(self,limit=2000):
        self.lock=threading.Lock();self.samples=deque(maxlen=limit);self.total=0;self.errors=0
    def record(self,status,ms,result=None):
        with self.lock:
            self.total+=1;self.errors+=status>=400
            self.samples.append((status,ms,result))
    def snapshot(self):
        with self.lock:
            rows=list(self.samples);total=self.total;errors=self.errors
        successful=[r for s,_,r in rows if s<400 and r is not None]
        cold=[int(i["new_item"]) for r in successful if r["known_user"] and r["model_version"]==REFERENCE for i in r["recommendations"]]
        violations=sum(sum(int(i["new_item"]) for i in r["recommendations"])<round(r["k"]*.1)
                       for r in successful if r["known_user"] and r["model_version"]==REFERENCE)
        fallback=sum(not r["known_user"] for r in successful)/len(successful) if successful else None
        latency=float(np.percentile([ms for _,ms,_ in rows],95)) if rows else None
        err=sum(s>=400 for s,_,_ in rows)/len(rows) if rows else None
        alerts=[]
        if fallback is not None and fallback>.20:alerts.append("Cold-user mix above 20%")
        if err is not None and err>.01:alerts.append("Error rate above 1%")
        if latency is not None and latency>50:alerts.append("Server p95 above 50 ms")
        if violations:alerts.append("Reference cold quota violation")
        return {"total_recommendation_requests":total,"total_errors":errors,"window_requests":len(rows),
                "window_error_rate":err,"window_server_p95_ms":latency,"cold_user_share":fallback,
                "reference_new_item_share":sum(cold)/len(cold) if cold else None,
                "reference_quota_violations":violations,"alerts":alerts}

def create_app(path=None,active=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.registry=Registry(path or os.environ.get("PRISM_ARTIFACT_DIR","artifacts"),active or os.environ.get("PRISM_MODEL_VERSION"))
        app.state.monitor=Monitor()
        yield
    app=FastAPI(title="PRISM Recommendation API",version="8.0.0",lifespan=lifespan)
    @app.middleware("http")
    async def measure(request:Request,call_next):
        if not request.url.path.startswith("/v1/recommend/"):return await call_next(request)
        start=time.perf_counter()
        try:response=await call_next(request)
        except Exception:
            app.state.monitor.record(500,(time.perf_counter()-start)*1000);raise
        app.state.monitor.record(response.status_code,(time.perf_counter()-start)*1000,getattr(request.state,"recommendation",None))
        return response
    @app.get("/health")
    def health():
        r=app.state.registry
        return {"status":"ready","model_version":r.active,"training_users":len(r.users),"catalog_items":len(r.item_ids)}
    @app.get("/v1/models")
    def models():
        r=app.state.registry
        return {"active":r.active,"versions":r.manifest["versions"],"artifact_sha256":r.manifest["sha256"],
                "historical_diagnostic":r.manifest.get("historical_diagnostic")}
    @app.get("/v1/recommend/{user_id}")
    def recommend(request:Request,user_id:int,k:int=Query(10,ge=5,le=20)):
        if user_id<1 or user_id>2**31-1:raise HTTPException(422,"Invalid demo user ID")
        if k not in KS:raise HTTPException(422,"Supported k: 5, 10, 20")
        result=app.state.registry.recommend(user_id,k)
        request.state.recommendation=result
        return result
    @app.get("/v1/metrics")
    def metrics():
        return app.state.monitor.snapshot()
    return app
app=create_app()
