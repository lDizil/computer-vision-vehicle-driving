"""One-device parity diagnostic; never changes the frozen evaluator backend."""

import argparse
from math import ceil
from pathlib import Path
from time import monotonic

import torch

from hybrid_drive.neural.native_scene_backbones import load_native_scene_bridge
from study.diagnostics_io import file_sha256,write_json


@torch.no_grad()
def probe(models_root, repeats):
    report={'scope':'native_mac_mps_model_component_only','cuda_available':torch.cuda.is_available(),
            'mps_available':torch.backends.mps.is_available(),'torch':str(torch.__version__),
            'status':'unavailable','results':{}}
    if not report['mps_available']:
        return report
    torch.set_num_threads(4)
    vision,language,provenance=load_native_scene_bridge(models_root)
    report['weights']=provenance['models']
    rng=torch.Generator().manual_seed(20261207)
    pixels=torch.rand((6,1,3,224,224),generator=rng,dtype=torch.float32)
    prefix=torch.rand((5,8,512),generator=rng,dtype=torch.float32)*.05
    report['results']['dino']=_compare(vision,vision,pixels,repeats)
    report['results']['pythia_binary']=_compare(language,language.binary_answer_logits,prefix,repeats)
    report['status']=('measured' if all('parity' in arm for arm in report['results'].values()) else 'partial')
    report['limitations']='Only isolated DINO and Pythia components with fixed synthetic inputs; no BEV, bridge, Sparse4D, transport or CARLA; diagnostic numeric deltas, no qualification.'
    return report


@torch.no_grad()
def _compare(module,fn,data,repeats):
    out={}
    values={}
    for device in ('cpu','mps'):
        try:
            module.to(device)
            if any(parameter.device.type!=device for parameter in module.parameters()):
                raise RuntimeError('Model parameters were not moved to the selected device')
            image=data.to(device)
            for _ in range(2):
                fn(image)
                if device=='mps':
                    torch.mps.synchronize()
            times=[]
            for _ in range(repeats):
                t=monotonic()
                values[device]=fn(image).detach().cpu()
                if device=='mps':
                    torch.mps.synchronize()
                times.append(1000*(monotonic()-t))
            finite=bool(torch.isfinite(values[device]).all())
            times.sort()
            out[device]={'samples':repeats,'p50_ms':times[ceil(.5*repeats)-1],'p95_ms':times[ceil(.95*repeats)-1],
                         'finite':finite,'output_shape':list(values[device].shape)}
        except (RuntimeError,NotImplementedError) as exc:
            out[device]={'status':'component_unsupported','error':str(exc).splitlines()[0][:400]}
    module.to('cpu')
    if (set(values)=={'cpu','mps'} and values['cpu'].shape==values['mps'].shape
            and all(torch.isfinite(row).all() for row in values.values())):
        cpu,mps=values['cpu'],values['mps']
        delta=(cpu-mps).abs()
        out['parity']={'max_abs_delta':float(delta.max()),'mean_abs_delta':float(delta.mean())}
        if cpu.ndim==2 and cpu.shape[-1]==2:
            out['parity'].update(binary_argmax_agreement=int((cpu.argmax(-1)==mps.argmax(-1)).sum()),
                                 binary_observations=cpu.shape[0])
    return out


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=10)
    args=parser.parse_args(argv)
    if not 3<=args.repeats<=30:
        parser.error('Choose 3–30 repeats per component')
    result=probe(args.assets,args.repeats)
    result['input_recipe_sha256']=file_sha256(Path(__file__))
    write_json(args.output,result)
    return 0 if result['status']=='measured' else 2


if __name__=='__main__':
    raise SystemExit(main())
