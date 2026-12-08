"""Keep physical outcomes and verify a distinct paired model-effect denominator."""

import argparse
import csv
from hashlib import sha256
import json
from os import environ
from pathlib import Path
import sys
from types import ModuleType


ROOT = Path(environ['MV_HEADLESS_ANALYSIS_REPO']).resolve(strict=True) if 'MV_HEADLESS_ANALYSIS_REPO' in environ else Path(__file__).resolve().parents[3]
PACKAGE = '_mv_bench2drive_study'
if PACKAGE not in sys.modules:
    package = ModuleType(PACKAGE)
    package.__path__ = [str(ROOT/'scripts/bench2drive/study')]
    sys.modules[PACKAGE] = package
from _mv_bench2drive_study.route_inference import BOOTSTRAP_SAMPLES, ANALYSIS_SEED, COMPARISONS, RoutePair, estimate, holm


TERMINAL = {'agent_failure','completed'}


def verify_arm(row):
    if row['status'] not in TERMINAL:
        return row['status']
    if row['trace_status']!='valid_trace' or row['native_weights_verified']!='True':
        return 'drive_trace_or_weights_unverified'
    if int(row['referee_frames'])!=int(row['valid_driver_frames']):
        return 'incomplete_driver_trace'
    if int(row['transport_error_ticks'] or 0) or int(row['wired_ticks'] or 0)!=int(row['worker_joined_ticks'] or 0):
        return 'transport_unqualified'
    if int(row['classified_new_plan_ticks'] or 0)<1:
        return 'no_verified_model_plan'
    return 'verified'


def prepare(root):
    root=root.resolve(strict=True)
    plan=root/'runs/final/manifest.json'
    source=root/'final-analysis'
    with (source/'episodes.csv').open() as stream:
        episodes={(p['route_id'],int(p['seed']),p['mode']):p for p in csv.DictReader(stream)}
    with (source/'pairs.csv').open() as stream:
        pairs={(p['route_id'],int(p['seed']),p['comparison']):p for p in csv.DictReader(stream)}
    manifest=json.loads(plan.read_bytes())
    digest=sha256(plan.read_bytes()).hexdigest()
    summary=json.loads((source/'summary.json').read_text())
    if (digest!=summary['manifest_sha256'] or manifest['profile']!='final' or manifest['stand'].get('local_renderer')!='xvfb-mesa-llvmpipe'
            or json.loads(plan.with_name('manifest-integrity.json').read_text())!={'manifest_sha256':digest}):
        raise ValueError('Not a bound Linux final matrix snapshot')
    if len(episodes)!=manifest['planned_episodes']:
        raise ValueError('Missing episode keys in the full plan summary')
    return manifest,digest,source,episodes,pairs


def evaluate(manifest, episodes, pairs):
    listing=[]
    comparisons=[]
    loss={}
    arm_checks={key:verify_arm(row) for key,row in episodes.items()}
    family={key:None for key in manifest['secondary_family']}
    for alt,base in COMPARISONS:
        name=f'{alt}-{base}'
        for endpoint in ('contact','success'):
            sample=[]
            for row in manifest['routes']:
                if row['tuning'] or endpoint=='contact' and not row['conflict_slice']:
                    continue
                route=row['route_id']
                for seed in manifest['seeds']:
                    match=pairs[route,seed,name]
                    bs,al=arm_checks[route,seed,base],arm_checks[route,seed,alt]
                    paired = bs==al=='verified' and match['prefix_status']=='verified'
                    if paired:
                        reason=None
                    elif bs==al=='verified':
                        reason=f"common_prefix:{match['prefix_status']}"
                    else:
                        reason=f'base:{bs};alternative:{al}'
                    def event(raw):
                        if raw not in {'True','False',''}:
                            raise ValueError('Unexpected Python boolean CSV event')
                        return None if raw=='' else raw=='True'
                    b,a=(event(match[f'{key}_{endpoint}']) for key in ('base','alternative'))
                    if paired and (b is None or a is None):
                        raise ValueError('Proof is marked verified without both outcomes')
                    # Keep one-sided counts only if the other side was not admitted.
                    rb=b if paired or bs=='verified' and al!='verified' else None
                    ra=a if paired or al=='verified' and bs!='verified' else None
                    sample.append(RoutePair(route,seed,rb,ra,reason))
                    if reason is not None:
                        loss[reason]=loss.get(reason,0)+1
                    listing.append({'comparison':name,'endpoint':endpoint,'route_id':route,'seed':seed,
                                    'base_physical_outcome':b,'alternative_physical_outcome':a,
                                    'base_proof':bs,'alternative_proof':al,'admitted_for_model_effect':paired,
                                    'exclusion':reason,'physical_transition':match[f'{endpoint}_transition']})
            stats=estimate(sample, endpoint=='success',endpoint=='contact')
            check=f'{name}:{endpoint}'
            if check in family:
                family[check]=stats['p_cluster_sign_flip_two_sided']
            comparisons.append({'comparison':name,'endpoint':endpoint,**stats})
    adjusted=holm(family)
    for entry in comparisons:
        entry['holm_adjusted_p']=adjusted.get(f"{entry['comparison']}:{entry['endpoint']}")
    return listing, comparisons, loss


def write(root, output):
    manifest,digest,source,episodes,pairs=prepare(root)
    listing,comparisons,loss=evaluate(manifest,episodes,pairs)
    report={'scope':'webots_local_linux_verified_pairs','manifest_sha256':digest,'bootstrap_draws':BOOTSTRAP_SAMPLES,
            'bootstrap_seed':ANALYSIS_SEED,'analysis_input_sha256':{f:sha256((source/f).read_bytes()).hexdigest()
                                                                  for f in ('episodes.csv','pairs.csv','summary.json')},
            'detailed_pair_endpoint_rows':len(listing),'comparisons':comparisons,'pair_endpoint_exclusions':loss,
            'interpretation':'Physical outcomes are retained unchanged. These stricter paired effects only use verified model outputs and common prefixes; descriptive local estimates, not official CARLA.'}
    output.mkdir()
    with (output/'pair-eligibility.csv').open('x',encoding='utf-8',newline='') as stream:
        table=csv.DictWriter(stream,fieldnames=tuple(listing[0])); table.writeheader(); table.writerows(listing)
    with (output/'verified-effects.json').open('x',encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False); stream.write('\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    return write(args.evidence,args.output)


if __name__=='__main__':
    result=main()
    print(json.dumps({row['comparison']+':'+row['endpoint']:row['matched_pairs'] for row in result['comparisons']}))
