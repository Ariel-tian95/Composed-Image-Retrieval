"""CLI. CPU default. No downloads, no GPU rental, no training."""
import argparse
from pathlib import Path
from .io_utils import read,save
from .prepare import preflight,prepare,runtime_check
from .evaluate import Experiment,report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['preflight','prepare','smoke','geometry','baseline','run','all','report'],required=True)
    p.add_argument('--fashion',type=Path,default=Path('data/fashion-iq'));p.add_argument('--visual-root',type=Path)
    p.add_argument('--imat',type=Path,help='Optional verified iMaterialist feature cache; never re-encode images for diagnostics')
    p.add_argument('--checkpoint',type=Path,default=Path('checkpoints/epoch_30.pt'))
    p.add_argument('--config',type=Path,default=Path(__file__).parent/'configs/protocol.json')
    p.add_argument('--prepared',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--allow-image-encoding',action='store_true')
    a=p.parse_args();
    if a.stage!='report' and (a.out.resolve()==a.prepared.resolve() or a.out.resolve().is_relative_to(a.prepared.resolve()) or a.prepared.resolve().is_relative_to(a.out.resolve())):
        p.error('prepared and out must be separate directories')
    if a.stage in ('preflight','prepare','all'):
        for dest in (a.prepared,a.out):
            for src in (a.fashion,a.visual_root or a.fashion,a.checkpoint.parent,*([a.imat] if a.imat else [])):
                if dest.resolve().is_relative_to(src.resolve()):p.error('output must not be inside input directory')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.stage=='report':report(a.out);return
    try:
        if a.stage in ('preflight','prepare','all'):
            cfg=read(a.config);visual=a.visual_root or a.fashion
            if a.stage=='preflight':
                info=preflight(a.fashion,visual,a.checkpoint,cfg,a.allow_image_encoding);save(a.out/'preflight.json',{'inputs':info,'runtime':runtime_check(a.device)});return
            prepare(a.fashion,visual,a.checkpoint,a.prepared,cfg,a.device,a.allow_image_encoding,imat=a.imat)
        if a.stage in ('smoke','geometry','baseline','run','all'):
            exp=Experiment(a.prepared,a.out,a.device)
            if a.stage=='smoke':exp.smoke()
            elif a.stage=='geometry':exp.stage_geometry()
            elif a.stage=='baseline':exp.audit_baseline()
            else:exp.run()
            if a.stage in ('run','all'):report(a.out)
    except Exception as e:
        # Do not overwrite a previous run when identity mismatches or preflight fails.
        save(a.out/'last_error.json',{'error':f'{type(e).__name__}: {e}'})
        if 'exp' in locals():
            exp.result.update(status='FAILED',error=str(e));exp.flush();exp.export();report(a.out)
        elif not (a.out/'results.json').exists():
            save(a.out/'results.json',{'status':'FAILED','metrics':{},'decisions':{},'error':str(e)});report(a.out)
        raise

if __name__=='__main__':main()
