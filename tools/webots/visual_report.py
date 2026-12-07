"""Regenerate the portable HTML from an immutably identified local snapshot."""

import base64
import csv
from collections import defaultdict
import hashlib
from html import escape
import json
from math import ceil
from pathlib import Path


ROOT: Path
NAMES = {'pedestrian-occluded':'Из-за фургона', 'pedestrian-occluded-mirror':'Зеркальный выезд',
         'side-crossing':'Боковой конфликт', 'pedestrian-clear':'Открытый обзор'}
MODES = {'A':'только Fast','B':'Fast + геометрия','C':'Fast + Slow без Veto','D':'полная связка'}
COLORS = {'A':'#576f91','B':'#a36228','C':'#a65071','D':'#067c6a'}
OUTCOMES = {'goal':'Цель','timeout':'Дедлайн','off_road':'Выезд из коридора','contact':'Контакт'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def confirmed_attempts(section):
    directory = ROOT / section
    result, unresolved, active = {}, [], []
    published = {'final':'final-resume-analysis', 'dev':'dev-analysis-final'}
    with (ROOT/published[section]/'episodes.csv').open(encoding='utf-8', newline='') as stream:
        inventory = list(csv.DictReader(stream))
    for item in inventory:
        if item['status'] == 'missing':
            continue
        p = directory/item['path']
        if not p.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f'Outside run tree: {p}')
        if item['status'] not in ('agent_failure', 'completed'):
            unresolved.append({**item, 'seed':int(item['seed'])})
            if item['status'] == 'incomplete':
                active.append(str(p.relative_to(directory)))
            continue
        attempts = p / 'attempt.json'
        if not attempts.is_file():
            if (p/'start.json').is_file():
                active.append(str(p.relative_to(directory)))
            continue
        a = load(attempts)
        identity = a['route_id'], a['seed'], a['mode']
        if a['status'] not in ('agent_failure','completed'):
            unresolved.append({**a,'path':str(p.relative_to(ROOT))})
            continue
        raw = p / 'evaluator.json'
        if sha(raw) != a['artifacts']['evaluator.json']:
            raise ValueError(f'Outcome checksum mismatch: {p.name}')
        if identity in result:
            raise ValueError('Duplicate admitted route × seed × mode')
        e = load(raw)
        assert e['seed'] == identity[1] and e['scenario'] == a['scenario']
        result[identity] = (p, a, e)
    return result, unresolved, active


def matching_keys(results):
    done = defaultdict(set)
    for route, seed, mode in results:
        done[route,seed].add(mode)
    return done


def table(final, manifest, unresolved):
    route_order = [x['route_id'] for x in manifest['routes']]
    unresolved_keys = {(x['route_id'],x['seed'],x['mode']) for x in unresolved}
    blocks = []
    for route in route_order:
        table_rows = []
        for seed in manifest['seeds']:
            if not any((route,seed,mode) in (set(final) | unresolved_keys) for mode in MODES):
                continue
            tds = []
            for mode in MODES:
                key = route,seed,mode
                if key not in final:
                    state = 'Не засчитан' if key in unresolved_keys else 'Нет данных'
                    tds.append(f'<td class="absent">{state}</td>')
                    continue
                _path,_a,v = final[key]
                outcome = OUTCOMES.get(v['status'],v['status'])
                progress = f"{v['progress_m']:.2f} м".replace('.',',')
                duration = f"{v['sim_time_s']:.2f} с".replace('.',',')
                contact = '<br><span class="tiny">пешеход</span>' if 'pedestrian' in v['collision_types'] else ''
                style = 'good' if v['status']=='goal' else 'danger' if v['collision_types'] else 'muted'
                tds.append(f'<td><span class="tag {style}">{escape(outcome)}</span><br>'
                          f'<span class="tiny">{progress} · {duration}</span>{contact}</td>')
            table_rows.append(f'<tr><th scope="row">{seed}</th>{"".join(tds)}</tr>')
        if not table_rows:
            blocks.append(f'<div class="empty">{NAMES[route]}: в этом снимке нет подтверждённых эпизодов.</div>')
            continue
        headings = ''.join(f'<th scope="col">{m} · {txt}</th>' for m,txt in MODES.items())
        blocks.append(f'<div class="scroller"><table><caption>{NAMES[route]}<br><code>{route}</code></caption>'
                      f'<thead><tr><th scope="col">Seed</th>{headings}</tr></thead><tbody>'
                      f'{"".join(table_rows)}</tbody></table></div>')
    return ''.join(blocks)


def genuine_jpegs(attempt, frame, names):
    manifest_path = attempt/'attempt.json'
    if manifest_path.is_file():
        pins=load(manifest_path)['artifacts']
        for name in ('trace.jsonl','images.jsonl'):
            assert sha(attempt/name)==pins[name]
    tick = next(x for x in rows(attempt/'trace.jsonl') if x['frame_id']==frame)
    relevant = {x['camera']:x for x in rows(attempt/'images.jsonl') if x['frame_id']==frame}
    result = []
    for name in names:
        row = relevant[name]
        assert row['unannotated'] and row['observation_sha256']==tick['observation_sha256']
        assert row['camera_sha256']==tick['camera_sha256'][name]
        image = attempt/row['path']
        raw = image.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==row['sha256'] and raw[:2]==b'\xff\xd8'
        result.append((name,base64.b64encode(raw).decode(),tick['sim_time_s']))
    return result


def gallery(pictures, label, wide=False):
    pieces=[]
    for camera, jpeg, t in pictures:
        suffix=' · ' + escape(label) if wide else ''
        pieces.append(f'<figure><img alt="{camera}: {escape(label)}" width="1600" height="900" '
                      f'loading="lazy" src="data:image/jpeg;base64,{jpeg}"><figcaption>{camera} · '
                      f'{t:.2f} с{suffix}</figcaption></figure>')
    return f'<div class="gallery{" wide" if wide else ""}">{"".join(pieces)}</div>'


def paired_progress(final, route, seed):
    lines, finals = {}, {}
    for mode in MODES:
        if (route,seed,mode) not in final:
            continue
        attempt,a,e = final[route,seed,mode]
        source = attempt/'referee.jsonl'
        assert sha(source) == a['artifacts']['referee.jsonl']
        data = rows(source)
        assert len(data)==e['frame_count'] and data[-1]['terminal_status']==e['status']
        series = [(x['sim_time_s'],x['progress_m']) for x in data]
        assert all(b[0]>a[0] for a,b in zip(series,series[1:]))
        lines[mode]=series
        finals[mode]=OUTCOMES.get(e['status'],e['status']).lower()
    return graph(lines,finals,NAMES[route])


def graph(lines, finals, heading):
    xmax=max(2,ceil(max(t for line in lines.values() for t,_ in line)/2)*2)
    ymax=max(5,ceil(max(y for line in lines.values() for _,y in line)/5)*5)
    X=lambda t: 46+608*t/xmax
    Y=lambda v: 247-204*v/ymax
    marks=[]; legends=[]
    for v in range(0,ymax+1,5):
        y=Y(v)
        marks.append(f'<path d="M46,{y:.2f} h608" stroke="#dce4ec"/><text x="38" y="{y+4:.2f}" text-anchor="end">{v}</text>')
    for t in range(0,xmax+1,2):
        x=X(t)
        marks.append(f'<path d="M{x:.2f},43 v204" stroke="#e5ebf1"/><text x="{x:.2f}" y="266" text-anchor="middle">{t}</text>')
    for mode, line in lines.items():
        color=COLORS[mode]
        coords=' '.join(f'{X(t):.2f},{Y(v):.2f}' for t,v in line)
        t,value=line[-1]
        marks.append(f'<polyline points="{coords}" fill="none" vector-effect="non-scaling-stroke" stroke="{color}" '
                     f'stroke-width="2.6"/><circle cx="{X(t):.2f}" cy="{Y(value):.2f}" r="4" fill="{color}"/>')
        legends.append(f'<span><i style="background:{color}"></i>{mode} · {finals[mode]} ({value:.2f} м)</span>')
    return (f'<div class="chart"><svg viewBox="0 0 684 290" role="img" aria-label="Пройденный путь: {heading}">'
            '<text x="46" y="25">Путь, м</text><text x="654" y="283" text-anchor="end">Время симуляции, с</text>'
            f'{"".join(marks)}</svg><div class="legend">{"".join(legends)}</div></div>')


def build(out):
    final, unresolved, active = confirmed_attempts('final')
    dev,_u,_v = confirmed_attempts('dev')
    plan = load(ROOT/'final'/'manifest.json')
    goal_n=sum(e['status']=='goal' for _p,_a,e in final.values())
    contact_n=sum(bool(e['collision_types']) for _p,_a,e in final.values())
    pairs=matching_keys(final)
    paired_ad=sum({'A','D'}<=modes for modes in pairs.values())
    full=sum(set(MODES)<=modes for modes in pairs.values())
    total=len(plan['routes'])*len(plan['seeds'])*len(plan['modes'])
    unresolved_keys={(a['route_id'],a['seed'],a['mode']) for a in unresolved}-set(final)
    summary = load(ROOT/'final-resume-analysis'/'summary.json')
    if summary['coverage']['with_terminal_referee_outcome'] != len(final):
        raise ValueError('HTML outcome count differs from the verified analysis')
    data_time=max(a['finalized_utc'] for _p,a,_e in final.values()) if final else '—'
    hybrid=dev['pedestrian-clear',73,'D'][0]
    chosen=final['pedestrian-occluded',0,'D'][0]
    calibration=load(ROOT/'calibration-tuned'/'calibration.json')
    headless=load(ROOT/'headless-validation'/'calibration'/'calibration.json')
    headless_runtime=load(ROOT/'headless-validation'/'runtime.json')
    preflight=gallery(genuine_jpegs(ROOT/'calibration-tuned',10,['CAM_F0']),'калибровочная мишень',True)
    contact=gallery(genuine_jpegs(ROOT/'contact-qualification',41,['CAM_F0']),'до контакта со статическим барьером',True)
    dev_cams=gallery(genuine_jpegs(hybrid,11,['CAM_F0','CAM_L0','CAM_R0','CAM_L2','CAM_R2','CAM_B0']),
                     'непринятый совет на кадре 11')
    final_cams=gallery(genuine_jpegs(chosen,80,['CAM_F0','CAM_L0','CAM_R0','CAM_L2','CAM_R2','CAM_B0']),
                       'контекст проезда, не кадр вмешательства')
    seen_ad = pairs.get(('pedestrian-occluded',0),set())
    status_text = ('A и D имеют сохранённые результаты — см. строку seed 0. Одна пара не оценивает эффект на выборке.'
                   if {'A','D'}<=seen_ad else
                   'Для этого же маршрута и seed Fast-only ещё не дал засчитанного исхода. Выгрыш D над A пока не измерен.')
    mirror_a=final.get(('pedestrian-occluded-mirror',0,'A'))
    mirror_b=final.get(('pedestrian-occluded-mirror',0,'B'))
    mirror_d=final.get(('pedestrian-occluded-mirror',0,'D'))
    mirror_note=''
    if mirror_a and mirror_b and mirror_d:
        ma,mb,md=(x[2] for x in (mirror_a,mirror_b,mirror_d))
        if ma['status']=='contact' and mb['status']=='goal' and md['status']=='timeout':
            mirror_note=(f'<div class="note"><b>Не всякий ноль контактов — успех.</b> В зеркальной сцене A столкнулся, '
                         f'B доехал до цели ({mb["progress_m"]:.0f} м), D остановился по дедлайну ({md["progress_m"]:.2f} м) '
                         'без контакта. Сравнение показывает и выигрыш геометрии, и потерю проезда у гибрида в одной сцене; '
                         'этот пример не заменяет общую статистику.</div>')
    repro = ('<p class="tiny">Снимок завершённых эпизодов: '+escape(data_time)+'. План, исходные JSON и трассы '
             'остаются отдельно; SHA-256 манифеста: <code>'+sha(ROOT/'final'/'manifest.json')+'</code>.</p>')
    visual_snapshot = '<div class="hero-image">'+gallery(genuine_jpegs(chosen,30,['CAM_F0']),
                                                          'фронтальная камера · локальный финальный проезд',True)+'</div>'
    text = f'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fast / Slow — первые результаты Webots</title><style>{CSS}</style></head><body>
<header><div class="wrap hero"><div><div class="eyebrow">ПРОТОТИП · ЛОКАЛЬНЫЙ ФИЗИЧЕСКИЙ СТЕНД</div>
<h1>Что изменил<br>гибрид Fast / Slow</h1><p class="lede">От калибровки камер до первого завершённого проезда.<br>
Измерения Webots R2027a на Mac arm64; не официальный CARLA / Bench2Drive.</p>
<div class="cards"><div><strong>{len(final)} / {total}</strong><span>итоговых прогонов с исходом</span></div>
<div><strong>{goal_n}</strong><span>достигли цели, все режимы</span></div><div><strong>{paired_ad}</strong><span>полных сравнений A и D</span></div></div>
</div>{visual_snapshot}</div></header>
<nav class="wrap"><a href="#method">Как устроено</a><a href="#bench">Калибровка</a><a href="#dev">Разбор решения</a>
<a href="#final">Итоги маршрутов</a><a href="#timing">Задержки</a><a href="#open">Что ещё не доказано</a></nav>
<main class="wrap">
<section id="method"><div class="eyebrow">01 / МЕТОД</div><h2>Одни входы и контроллер, четыре режима</h2>
<div class="flow"><span>6 RGB + 3 навигационных датчика</span><b>→</b><span>Fast: банк траекторий</span><b>→</b>
<span>Slow: предложить другой вариант</span><b>→</b><span>Safety Veto: проверить основание</span><b>→</b><span>Управление</span></div>
<p>Акторы и контакты доступны оценщику, а не модели. До первого различия команд сравниваем хеши входа,
банк траекторий и исходный выбор Fast. После изменения команды обе ветви получают свои новые кадры.</p>
<div class="mode-list">{''.join(f'<div><b style="color:{COLORS[m]}">{m}</b> {txt}</div>' for m,txt in MODES.items())}</div></section>
<section id="bench"><div class="eyebrow">02 / ПОДГОТОВКА</div><h2>Камеры, физика и контакт подтверждены отдельно</h2>
<div class="two"><article><h3>Оптика и обратная связь</h3><p>{calibration['consecutive_full_sensor_packets']} последовательных полных пакетов.
В {calibration['with_independent_motion_and_changed_camera']} подтверждённых переходах видны и движение по независимому измерению,
и смена изображения. Ошибка проекции трёх мишеней фронтальной камеры — до 2,95 px. Боковые и задние камеры этим тестом не калибровались.</p>{preflight}</article>
<article><h3>Контроль столкновения</h3><p>На кадре 52 (2,60 с) оценщик зафиксировал физический контакт со статическим барьером.
На фото — более ранний сохранённый кадр 41, не само столкновение. Здесь команды скриптовые: этот пример не входит в статистику моделей.</p>{contact}</article></div>
<div class="note"><b>Без окна на Mac — тоже проверено.</b> В отдельной Linux-VM с виртуальным экраном получено
{headless['consecutive_full_sensor_packets']} полных пакетов и {headless['verified_next_tick_commands']} подтверждённых команд.
Рендер: {escape(headless_runtime['graphics']['renderer'])}; модели здесь не запускались. Не смешиваем этот тест с результатами Darwin.</div></section>
<section id="dev"><div class="eyebrow">03 / DEV · ОТКРЫТЫЙ ОБЗОР · SEED 73</div><h2>Veto действительно меняет управление, но ещё не качество проезда</h2>
<p>На кадре 11 Slow предложил <code>ease_off</code>. Без Veto (C) эта команда не вывела автомобиль из стоянки:
на этом прогоне 0 м и 210 защитных тактов за основной интервал. В D Veto не нашёл основания для переключения и оставил <code>accelerate</code>.</p>{dev_cams}
<div class="note"><b>Кадр 211 — принятие другого совета.</b> На одинаковых наблюдении и банке D вместо газа 0,214
применил тормоз 0,108. На следующем такте D отстал от A примерно на 3 мм, изменились все шесть RGB-хешей.
JPEG для этого кадра не сохранены. Обе ветви закончили по дедлайну и не столкнулись.</div>
{paired_progress(dev,'pedestrian-clear',73)}</section>
<section id="final"><div class="eyebrow">04 / НЕЗАВЕРШЁННАЯ МАТРИЦА · 3 МАРШРУТА × 5 SEED × 4 РЕЖИМА</div>
<h2>D прошёл 24 м за 9,85 с без контакта</h2>
<p>Сцена «Из-за фургона», seed 0. Подтверждены исполненные советы: <code>brake</code> вместо <code>ease_off</code> на кадре 61 и <code>accelerate</code> вместо <code>brake</code> на кадре 191.
На этих двух кадрах есть журналы и состояние актуаторов, но не JPEG. Ниже сохранённый кадр 80 (<b>контекст проезда</b>, а не момент решения).</p>
{final_cams}<p class="note">{status_text} Этот эпизод показывает, что гибрид может пройти сцену, но не доказывает предотвращение столкновения.</p>
{paired_progress(final,'pedestrian-occluded',0)}{mirror_note}
<h3>Принятые к учёту результаты</h3>
<p>{len(final)} из {total} зафиксированы · {goal_n} целей · {contact_n} эпизодов с контактом · {len(unresolved_keys)}
незасчитанных ключей уже с попыткой · {full} полных наборов A–D для одного маршрута и seed.</p>
{table(final,plan,unresolved)}{repro}</section>
<section id="timing"><div class="eyebrow">05 / ВРЕМЯ</div><h2>Пошаговая физика и отдельная нагрузка 1× — разные тесты</h2>
<div class="two"><article><h3>Пошагово, DEV</h3><p>D: 19 запусков Slow / 230 входных тактов; из 23 тактов модельного обмена — 19.
9 отклонений Veto и 1 подтверждённая замена команды. p95 работы Slow 3561 мс; 0 из 19 ответов за 300 мс.
Физика ждала callback, поэтому это не проверка 100 мс.</p></article><article><h3>Независимый такт</h3>
<p>По 230 тактов после прогрева в A и D. Отклонение от расписания 34,6 / 41,1 мс при допуске 12 мс.
Модель получила лишь 11 / 12 пакетов и не собрала точную предысторию 0,5 с. В обоих режимах 0 новых планов и 230 защитных команд.
Нулевой запуск Slow здесь не считается успехом: по сути Slow не был испытан.</p></article></div></section>
<section id="open"><div class="eyebrow">06 / ВЫВОД</div><h2>Пока подтверждена связь компонентов, не заявленный эффект</h2>
<ul><li>Заставить Fast получать причинную историю в независимом такте, затем измерить p95 и покрытие к дедлайну.</li>
<li>Закрыть запланированные эпизоды, учитывать только сопоставимые пары и рассчитать интервалы. Эффект «−25% контактов при потере не более 5 п. п. успехов» пока не оценён.</li>
<li>В зеркальной сцене сняты две отдельные ветви на 2,5 с с одинаковым исходным состоянием. Альтернативный трекер отклонился от закреплённой траектории до 1,09 м (допуск 0,25 м), поэтому пара не получила метку для матрицы ошибок триггера.</li>
<li>Есть слепые карточки из подлинных кадров и формы. Ручных оценок нет; без них нельзя утверждать качество объяснений.</li>
<li>Официальные 4 400 эпизодов Bench2Drive/CARLA не заменяются этим локальным набором.</li></ul></section>
</main><footer><div class="wrap">Локальная демонстрация · изображения встроены, интернет не нужен · графики из реальной трассы Webots</div></footer>
</body></html>'''
    out.write_text(text,encoding='utf-8')
    print(json.dumps({'html':str(out),'sha256':sha(out),'terminal_outcomes':len(final),'planned':total,
                      'unresolved':len(unresolved_keys),'active':len(active),'ad_pairs':paired_ad,
                      'complete_abcd':full,'goals':goal_n,'contacts':contact_n,'snapshot_utc':data_time}))


CSS = '''
:root{color-scheme:light;--text:#142f46;--muted:#4e677e;--accent:#0f7566;--line:#dce7ed;--bg:#f4f8fa}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;color:var(--text);background:var(--bg);font:16px/1.58 system-ui,-apple-system,sans-serif}
h1,h2,h3{line-height:1.13;margin:.1em 0 .55em;font-weight:650}h1{font-size:clamp(2.6rem,6.6vw,5.3rem);letter-spacing:-.06em}
h2{font-size:clamp(1.75rem,4vw,2.7rem);letter-spacing:-.04em}h3{font-size:1.35rem;letter-spacing:-.022em}p{margin:.65em 0 1em}a{color:inherit}
header{background:#092940;color:#f6fafb;border-bottom:6px solid #29a693}.wrap{max-width:1180px;padding:0 24px;margin:auto}
.hero{padding-block:52px 44px;display:grid;grid-template-columns:1.15fr .85fr;gap:3rem;align-items:center}.hero img{outline:1px solid #83a2b9}
.eyebrow{font-size:.77rem;letter-spacing:.14em;font-weight:720;color:#147967;margin-bottom:12px}header .eyebrow{color:#8fddc8}.lede{color:#d2e3ee}
.cards,.mode-list,.flow,.legend{display:flex;flex-wrap:wrap;gap:.65rem}.cards>div{background:#16425b;border:1px solid #235470;padding:.62rem .85rem;border-radius:.8rem}
.cards strong{display:block;letter-spacing:-.045em;font-size:1.72rem;color:#c0f7df}.cards span{font-size:.79rem;color:#e3eff4}nav{display:flex;gap:1.4rem;flex-wrap:wrap;padding-block:16px!important;font-size:.86rem;color:#1d6f65}
main section{background:white;border:1px solid var(--line);border-radius:1.1rem;padding:clamp(18px,4vw,44px);margin:0 0 1rem;scroll-margin-top:12px}
.flow{align-items:center}.flow span,.mode-list div{padding:.48rem .7rem;border-radius:.58rem;background:#edf5f5;font-weight:540}.flow b{color:#177969}.mode-list b{margin-right:.35rem}
.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}.two article{background:#f4f8fb;border:1px solid var(--line);padding:1rem 1.1rem;border-radius:1rem}
.gallery{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.6rem;margin:.75rem 0}.gallery.wide{display:block}.gallery figure{margin:0;color:#527087}
.gallery img{object-fit:cover;display:block;width:100%;height:auto;border-radius:.65rem}.gallery figcaption{font-size:.72rem;margin:.18rem 0 .4rem}.hero .gallery figure{color:#c3d6e1}
.note,.empty{background:#e8f4f0;border-left:4px solid #299581;padding:.8rem 1rem;margin:1.2rem 0;border-radius:.25rem .7rem .7rem .25rem}
.chart{background:#f8fbfd;border:1px solid var(--line);padding:.75rem;margin:.9rem 0;border-radius:.95rem}.chart svg{display:block;width:100%;max-height:300px}
.chart text{font:12px system-ui;fill:#536d84}.legend{justify-content:center}.legend i{display:inline-block;width:.8rem;height:.8rem;border-radius:50%;vertical-align:-.08em;margin-right:.35rem}
.legend span,.tiny{font-size:.78rem;color:#506981}.scroller{overflow-x:auto;border:1px solid var(--line);border-radius:.7rem;margin:1rem 0}
table{width:100%;border-collapse:collapse;min-width:630px}caption{text-align:left;font-weight:650;padding:.75rem;background:#f3f7fa}th,td{text-align:left;border-top:1px solid var(--line);padding:.65rem .75rem;vertical-align:top}thead{font-size:.85rem}
.tag{display:inline-block;border-radius:20px;padding:.13rem .5rem;font-size:.77rem}.good{color:#085d52;background:#def6ec}.danger{color:#913a59;background:#f9e5ed}.muted{color:#415e77;background:#ecf0f3}.absent{color:#597084;font-size:.82rem}
footer{background:#0b2940;color:#d4e5ee;padding:1.5rem 0;font-size:.84rem;margin-top:1.2rem}code{overflow-wrap:anywhere;color:#225271}
@media(max-width:760px){.hero,.two{grid-template-columns:1fr}.hero-image{max-width:542px}.gallery{grid-template-columns:1fr 1fr}.flow b{display:none}.wrap{padding-inline:14px}.hero{gap:1rem;padding-block:36px 22px}}
@media print{body{background:white}nav,.hero-image{display:none}header{color:#142f46;background:white}.lede,.cards span{color:#142f46}.cards>div{background:white}.cards strong{color:#142f46}main section{border:none;break-inside:avoid}.scroller{overflow:visible}}
'''


if __name__ == '__main__':
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--evidence', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    ROOT = args.evidence.resolve(strict=True)
    build(args.output)
