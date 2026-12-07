"""Show actual Webots frames alongside controls from the first observed A/B case."""

import argparse
from base64 import b64encode
import csv
from hashlib import sha256
from html import escape
import json
from pathlib import Path


FRAMES = (11,21,30,41,79,80,81,120)
SCENARIO = 'staggered-crossings'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_rows(path):
    return (json.loads(row) for row in path.read_text(encoding='utf-8').splitlines())


def view(folder):
    receipt=load(folder/'attempt.json')
    sources=('evaluator.json','worker.log','trace.jsonl','images.jsonl')
    for key in sources:
        if sha256((folder/key).read_bytes()).hexdigest()!=receipt['artifacts'][key]:
            raise ValueError(f'Storyboard source checksum mismatch: {key}')
    trace={r['frame_id']:r for r in read_rows(folder/'trace.jsonl')}
    image={r['frame_id']:r for r in read_rows(folder/'images.jsonl') if r['camera']=='CAM_F0'}
    workers={}
    for line in (folder/'worker.log').read_text(encoding='utf-8').splitlines():
        if line.startswith('MV_FRAME_TRACE '):
            r=json.loads(line.partition(' ')[2]); workers[r['frame']]=r
    result={}
    for frame in FRAMES:
        if frame not in image:
            continue
        step=trace[frame]; photo=image[frame]; w=workers.get(frame)
        asset=folder/photo['path']
        if not asset.resolve().is_relative_to(folder) or asset.is_symlink():
            raise ValueError('Storyboard camera file escaped its attempt')
        data=asset.read_bytes()
        if (sha256(data).hexdigest()!=photo['sha256'] or photo['camera_sha256']!=step['camera_sha256']['CAM_F0']
                or photo['observation_sha256']!=step['observation_sha256']):
            raise ValueError('Storyboard frame not bound to sensor capture')
        if w is not None and w['source_sha256']!=step.get('wire_sha256'):
            raise ValueError('Storyboard worker not aligned to camera capture')
        result[frame]=(step, w, b64encode(data).decode('ascii'))
    return load(folder/'evaluator.json'),result


def figure(frame, arm):
    if frame not in arm:
        return '<figure class="missing">Кадр отсутствует: после окончания проезда или не сохранялся.</figure>'
    step,w,image=arm[frame]
    command=step['command']
    raw=w.get('fast_choice_id') if w else None
    action=w.get('selected_id') if w else None
    actual=step.get('actuator_readback')
    act=(f'газ {actual["throttle"]:.3f}; тормоз {actual["brake"]:.3f}' if actual and step['command_applied']
         else 'обратное чтение команды отсутствует')
    if command['kind']=='held':
        label=f'удерживает команду с кадра {command["source_frame_id"]}'
    elif command['kind']=='protective':
        label='защитный тормоз'
    else:
        label=f'Fast предложил {raw}; принято {action}' if raw else command['kind']
    return (f'<figure><img alt="Наблюдение камеры CAM_F0, кадр {frame}" src="data:image/jpeg;base64,{image}">'
            f'<figcaption>{escape(label)}<br>{escape(act)} · x = {step["pose_xyz_enu"][0]:.2f} м</figcaption></figure>')


def build(root, output):
    frozen=root/'runs/final'
    with (root/'final-analysis/pairs.csv').open() as stream:
        pairs=[row for row in csv.DictReader(stream) if (row['route_id'],row['seed'],row['comparison'])==(SCENARIO,'0','B-A')]
    if len(pairs)!=1 or pairs[0]['prefix_status']!='verified' or pairs[0]['first_differing_frame']!='11':
        raise ValueError('This explanatory case is not supported by the complete, verified A/B prefix')
    a, af = view(frozen/f'episodes/{SCENARIO}/0/A/attempt-0001')
    b, bf = view(frozen/f'episodes/{SCENARIO}/0/B/attempt-0001')
    if (a['status'],b['status'])!=('contact','goal'):
        raise ValueError('Expected independently witnessed contact and successful arrival')
    sections=''.join(f'<section><h2>Кадр {i} · физика {i*0.05:.2f} с</h2>'
                     f'<div class="grid">{figure(i,af)}{figure(i,bf)}</div></section>' for i in FRAMES)
    text=f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Два пешехода: Fast и Fast + геометрия</title><style>
body{{font:16px/1.5 system-ui,sans-serif;background:#f3f7fa;color:#142e47;margin:0}}main,header>div{{margin:auto;max-width:1180px;padding:24px}}header{{background:#0b2941;color:white}}h1{{line-height:1.04;font-size:clamp(2rem,4vw,4rem)}}.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}figure{{margin:0;background:#f1f7f8;border-radius:12px;overflow:hidden;padding-bottom:8px}}img{{display:block;width:100%;height:auto}}figcaption,.missing{{padding:8px}}section{{margin:1rem 0;padding:16px;background:white;border-radius:12px}}h2{{margin:0 0 8px}}p{{max-width:87ch}}@media(max-width:700px){{.grid{{gap:8px}}main,header>div{{padding:10px}}figcaption{{font-size:.77rem}}}}
</style><header><div><h1>Где геометрия изменила исход</h1><p>Два пешехода · Webots Linux · seed 0. Слева A: только Fast. Справа B: те же камеры и Fast, но с детерминированной проверкой геометрии.</p></div></header>
<main><p>До кадра 11 входы, банк и исходный выбор Fast совпадали. В этот момент B заменил <code>ease_forward</code> на <code>ease_off</code>. Дальше у каждого проезда свои кадры. Оценщик A зарегистрировал контакт на кадре {a['first_contact_frame']} (прогресс {a['progress_m']:.2f} м), B дошёл до цели ({b['progress_m']:.0f} м) без контакта. Это единичный пример вклада геометрии, не доказательство эффекта D и не контрфактическая метка.</p>
<p>Ниже — сохранённые снимки фронтальной камеры, не видео. На последнем тике A регистрируется контакт; новую команду этого тика по следующему кадру уже не подтверждали.</p>{sections}</main></html>'''
    with output.open('x',encoding='utf-8') as stream:
        stream.write(text)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    build(args.evidence.resolve(strict=True),args.output)


if __name__=='__main__':
    main()
