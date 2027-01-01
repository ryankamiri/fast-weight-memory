"""Same workers and artifacts on either A100 size when 40 GB runners are unavailable."""
from scripts import modal_skills203 as b,modal_skills204 as r
import modal
NAME='taal-203-capacity-fallback'
app=modal.App(NAME,include_source=False)
@app.function(image=b.image,**dict(b.m.opts,gpu='A100',max_containers=8,timeout=1700))
def run(c):
    return (r if c['app']==r.NAME else b).run.local(c)
