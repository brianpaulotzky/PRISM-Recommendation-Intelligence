from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial
from threading import Thread
from pathlib import Path
import os
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
server=ThreadingHTTPServer(("127.0.0.1",0),partial(SimpleHTTPRequestHandler,directory=root/"docs"))
Thread(target=server.serve_forever,daemon=True).start()
try:
    with sync_playwright() as p:
        opts={"headless":True,"args":["--no-sandbox"]}
        if os.environ.get("CHROMIUM_PATH"): opts["executable_path"]=os.environ["CHROMIUM_PATH"]
        browser=p.chromium.launch(**opts)
        errors=[]
        for viewport in [{"width":1280,"height":900},{"width":390,"height":844}]:
            page=browser.new_page(viewport=viewport)
            page.on("pageerror",lambda err: errors.append(str(err)))
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            page.get_by_text("Measured offline benchmark",exact=False).wait_for()
            assert page.locator("#scatter circle").count()==350
            page.locator("#p5tiers tr").first.wait_for()
            page.locator("#p10rows tr").first.wait_for()
            assert page.locator("#p10rows tr").count()==9
            assert "SVD-16" in page.locator("#p10finding").inner_text()
            page.locator("#p10cohort").select_option("full")
            assert page.locator("#p10rows tr").count()==20
            assert "Quota 0% / MMR 0.15" in page.locator("#p10finding").inner_text()
            page.locator("#p10metric").select_option("recall")
            assert page.locator("#p10bars .bar").count()==5
            page.locator("#p9rows tr").first.wait_for()
            assert page.locator("#p9rows tr").count()==2
            assert page.locator("#p9drift .bar").count()==3
            assert page.locator("#p9gates tr").count()==4
            assert "76" in page.locator("#p9rows").inner_text()
            page.locator("#p9window").select_option("later_diagnostic")
            assert "87" in page.locator("#p9rows").inner_text()
            assert "Champion restored" in page.locator("#p9rollback").inner_text()
            page.locator("#p8rows tr").first.wait_for()
            assert page.locator("#p8rows tr").count()==3
            assert page.locator("#p8chart rect").count()==9
            page.locator("#p8metric").select_option("throughput")
            assert page.locator("#p8chart rect").count()==3
            assert page.locator("#p8monitor tr").count()==2
            page.locator("#p7rows tr").first.wait_for()
            assert page.locator("#p7rows tr").count()==4
            assert page.locator("#p7ci circle").count()==4
            page.locator("#p7regime").select_option("No support")
            assert "NOT IDENTIFIABLE" in page.locator("#p7finding").inner_text()
            page.locator("#p7regime").select_option("Weak overlap")
            assert page.locator("#p7rows tr").count()==4
            assert page.locator("#p7monitor tr").count()==8
            assert page.locator("#p7power polyline").count()==2
            page.locator("#p6rows tr").first.wait_for()
            assert page.locator("#p6rows tr").count()==6
            assert page.locator("#p6curve polyline").count()==6
            page.locator("#p6scenario").select_option("Drift")
            page.locator("#p6regime").select_option("All arms")
            page.locator("#p6metric").select_option("curve_reward")
            assert page.locator("#p6arms tr").count()==4
            assert page.locator("#p5tiers tr").count()==4
            assert "guardrail missed" in page.locator("#p5finding").inner_text()
            page.locator("#p5segment").select_option("affinity")
            assert page.locator("#p5groups tr").count()==3
            page.locator("#p5model").select_option("Popularity")
            assert page.locator("#p5ci circle").count()==3
            page.locator("#p4bars .bar").first.wait_for()
            assert page.locator("#p4trade circle").count()==15
            assert "Quota 10%" in page.locator("#p4selection").inner_text()
            page.locator("#p4metric").select_option("cold.recall")
            page.locator("#p4filter").select_option("all")
            assert page.locator("#p4rows tr").count()==15
            page.locator("#p3bars .bar").first.wait_for()
            assert page.locator("#p3bars .bar").count()==8
            assert page.locator("#p3embedding circle").count()==350
            page.locator("#p3cohort").select_option("cold_only")
            assert "Two-tower" in page.locator("#p3finding").inner_text()
            page.locator("#p3metric").select_option("recall")
            assert "0.6470" in page.locator("#p3finding").inner_text()
            page.locator("#p3cohort").select_option("warm")
            page.locator("#p2rows tr").first.wait_for()
            assert page.locator("#p2rows tr").count()==6
            assert "SVD-16" in page.locator("#p2finding").inner_text()
            page.locator("#cohort").select_option("cold_onboard")
            assert "Item cosine CF" in page.locator("#p2finding").inner_text()
            page.locator("#cohort").select_option("cold_zero")
            assert page.locator("#p2rows tr").count()==1
            assert page.locator("#rows tr").count()==2
            assert "0.1596" in page.locator("#finding").inner_text()
            page.locator("#metric").select_option("coverage")
            assert "Item cosine CF" in page.locator("#finding").inner_text()
            page.locator("#k").select_option("20")
            assert "0.1132" in page.locator("#finding").inner_text()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.close()
        assert not errors,errors
        browser.close()
finally:
    server.shutdown()
print("Dashboard passed desktop and mobile interaction smoke tests.")
