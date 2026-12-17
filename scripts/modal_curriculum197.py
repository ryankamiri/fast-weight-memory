"""Matched data interventions on the selected adapter with continued optimizer."""
from scripts import modal_identity196 as prior
from scripts.modal_identity196 import modal,w,m,digest
NAME='taal-197-competition'
ROOT=prior.ROOT.parent/NAME
T=w.T.parent/'197_curriculum'
app=modal.App(NAME,include_source=False)
image=prior.first.image.add_local_file(T/'stream.json','/stream197.json')
arms=['diverse','mixed','swaps','variable','staged']
def check(c):
    prior.check(c['parent'])
    assert c['source']==digest(__file__) and c['parent_source']==digest(prior.__file__)
    assert c['app']==NAME and c['arm'] in arms and c['steps']==128
    assert c['name']=='curriculum-'+c['arm'] and c['arch']==c['parent']['arm']
    assert all(c[k]==c['parent'][k] for k in ('objective','ref','data'))
    assert len(c['pilot'])==64

@app.function(image=image,**dict(m.opts,max_containers=5,timeout=650))
def run(c):
    check(c)
    return prior.execute(c,ROOT,prior.ROOT/c['parent']['name']/'pilot.pt','/stream197.json',c['ref'])
