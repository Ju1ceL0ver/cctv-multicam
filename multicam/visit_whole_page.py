"""Read candidates and record owner judgements without changing people_answers.json."""
import re
import hashlib
import json
from pathlib import Path
from storage import atomic_json, file_lock, read_json
from visit_interaction_review import compare, identity_evidence, normalize, replay_clock

PAGE = '''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Визит целиком</title><link rel="icon" href="data:,"><style>body{font:16px system-ui;background:#151515;color:#eee;margin:24px;max-width:1000px}input,button,select{font:inherit;padding:8px;margin:4px;background:#333;color:#eee;border:1px solid #666;border-radius:5px}video{width:360px;max-width:100%}svg{width:360px;max-width:100%;height:auto;aspect-ratio:1;background:#242424}article{border-top:1px solid #555;padding:20px 0}.muted{color:#bbb}pre{white-space:pre-wrap}</style>
<h1>Визит целиком</h1><input id="day" aria-label="День" type="date"><button id="load">Показать</button><p id="status" role="status"></p><div id="replay"></div><div id="list"></div>
<script src="/static/visit_interaction_review.js" defer></script>
<script>
const day=document.querySelector('#day'),list=document.querySelector('#list'),status=document.querySelector('#status');
const pilot=new URLSearchParams(location.search).get('pilot')||'', pilotParam=pilot?'&pilot='+encodeURIComponent(pilot):'';
day.value=new URLSearchParams(location.search).get('day')?.replace(/^(....)(..)(..)$/,'$1-$2-$3')||new Date().toLocaleDateString('en-CA');
const hms=s=>new Date(s*1000).toISOString().slice(11,19);
const el=(tag,text)=>{let e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e};
async function load(){list.replaceChildren();document.querySelector('#replay').replaceChildren();status.textContent='Загрузка…';try{let r=await fetch('/api/wholevisits?day='+day.value.replaceAll('-','')+pilotParam);if(!r.ok)throw Error('Нет готовых визитов за этот день');let d=await r.json();status.textContent='Кандидатов: '+d.visits.length+'. Проверено: '+d.quality.verified_visits+'. Склейка и взаимодействия требуют проверки владельца.';
const displayId=v=>pilot?'Трек '+(v.fragments?.[0]?.split(':').at(-1)??v.id):'Визит '+(d.visits.indexOf(v)+1);
if(d.replay){const video=el('video');video.controls=true;video.preload='metadata';video.style.width='100%';video.src='/api/wholevisits/replay?day='+d.day+pilotParam;const replay=document.querySelector('#replay');replay.append(el('h2','Камеры и план зала'),video);if(d.interaction_review)replay.append(mountInteractionReview(d,pilot,video,displayId));}
const shown=pilot?[...d.visits].sort((a,b)=>Number(b.role==='customer')-Number(a.role==='customer')):d.visits;
for(let v of shown){let a=el('article');a.append(el('h2',displayId(v)+' · '+hms(v.start||0)+'–'+hms(v.end||0)),el('p','Роль: '+({customer:'покупатель',staff:'сотрудник',unknown:'не определена'}[v.role]||'не определена')+' · '+(v.door_bounded?'Есть вход и выход':'Не хватает входа или выхода')+' · разрывов: '+v.coverage_gaps.length+(v.cameras?.length?' · камеры '+v.cameras.map(c=>c.replace('cam','')).join(', '):'')));
if(v.media.status==='ready'){let vid=el('video');vid.controls=true;vid.preload='metadata';vid.src='/api/wholevisits/media?day='+d.day+'&id='+v.id+'&ext=mp4'+pilotParam;a.append(vid)}else a.append(el('p','Видео: '+({missing_detection_provenance:'нет исходных рамок человека',role_not_customer:'роль покупателя не подтверждена',not_requested:'ещё не собрано',failed:'ошибка сборки',expired:'срок хранения 30 дней истёк'}[v.media.status]||'ещё не готово')));
let pts=v.trajectory;if(pts.length){let xs=pts.map(p=>p[1]),ys=pts.map(p=>p[2]),x=Math.min(...xs),y=Math.min(...ys),w=Math.max(...xs)-x||1,h=Math.max(...ys)-y||1;let svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox',`${x-1} ${y-1} ${w+2} ${h+2}`);svg.setAttribute('aria-label','Траектория в метрах; разрывы не соединены');let runs=[],run=[];pts.forEach((p,i)=>{if(i&&p[0]-pts[i-1][0]>3){runs.push(run);run=[]}run.push(p)});runs.push(run);for(let run of runs){let line=document.createElementNS(svg.namespaceURI,'polyline');line.setAttribute('points',run.map(p=>p[1]+','+p[2]).join(' '));line.setAttribute('fill','none');line.setAttribute('stroke','#69d9a1');line.setAttribute('stroke-width',Math.max(w,h)/150);svg.append(line)}a.append(svg)}
a.append(el('p','Зоны: '+(v.zones.length?v.zones.map(z=>z.name+': '+z.seconds+' с').join('; '):'не заданы на плане')),el('p',v.interactions.length?'Взаимодействия: '+v.interactions.map(x=>hms(x.start)+'–'+hms(x.end)+' · '+(x.near_seconds??x.seconds)+' с рядом · сотрудник '+(pilot?(d.visits.find(r=>r.id===x.staff)?.fragments?.[0]?.split(':').at(-1)??x.staff):d.visits.findIndex(r=>r.id===x.staff)+1)).join('; '):'Взаимодействия не найдены. Нужна проверка.'));
let saved=d.review[v.id]||{};for(let [field,label,choices] of [['purity','Чистота',[['','Выбрать'],['clean','Один человек'],['mixed','Есть чужой человек'],['unsure','Не понять']]],['wholeness','Полнота',[['','Выбрать'],['whole','Визит целиком'],['partial','Есть пропуски'],['unsure','Не понять']]],['interactions','Взаимодействия',[['','Выбрать'],['correct','Верно'],['wrong','Есть ошибка'],['unsure','Не понять']]]]){let l=el('label',label),s=el('select');for(let [value,text]of choices){let o=el('option',text);o.value=value;s.append(o)}s.value=saved[field]||'';s.onchange=async()=>{saved[field]=s.value;let r=await fetch('/api/wholevisits/review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({day:d.day,id:v.id,pilot,...saved,evidence:v.evidence})});status.textContent=r.ok?'Ответ сохранён':'Ответ не сохранён'};l.append(s);a.append(l)}list.append(a)}}catch(e){status.textContent=e.message}}
document.querySelector('#load').onclick=load;document.addEventListener('DOMContentLoaded',load);</script></html>'''


def evidence(visit):
    fields = {k:visit.get(k) for k in ('fragments','trajectory','entry','exit','role','interactions')}
    return hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()


def register(app, root):
    from flask import request, jsonify, abort, send_file
    def folder(day, pilot=''):
        if not isinstance(day, str) or not re.fullmatch(r'\d{8}', day): abort(400)
        base = Path(root()) / 'data/visits' / day
        if pilot:
            if not isinstance(pilot, str) or not re.fullmatch(r'cam2_pilot_' + day + r'_\d{4}_\d{4}', pilot): abort(400)
            return base / 'pilots' / pilot
        return base
    def visit_id(value):
        if not isinstance(value, str) or not re.fullmatch(r'v_[A-Za-z0-9_]+', value): abort(400)
        return value

    def interactions(base, pilot, data):
        clock = replay_clock(Path(root()), pilot, data) if (base / 'replay.mp4').is_file() else None
        if clock is None:
            return None
        fingerprint = identity_evidence(data, clock)
        saved = read_json(base / 'interaction_review.json', {}).get('versions', {})
        reviews = saved.get(fingerprint, {})
        short = read_json(base / 'short_contacts.json', {})
        suggestions = [e for e in short.get('episodes', []) if e.get('suggested')] if short.get('evidence') == fingerprint else []
        return dict(clock=clock, evidence=fingerprint, visits=reviews,
                    score=compare(data, reviews) if reviews else None,
                    stale=bool(saved) and fingerprint not in saved, short_contacts=suggestions)
    @app.get('/wholevisits')
    def page(): return PAGE
    @app.get('/api/wholevisits')
    def data():
        pilot = request.args.get('pilot','')
        base = folder(request.args.get('day',''), pilot)
        data = read_json(base/'index.json',None)
        if data is None: abort(404)
        reviews = read_json(base/'whole_review.json',{})
        current_review = {}
        for visit in data.get('visits',[]):
            visit['evidence'] = evidence(visit)
            if reviews.get(visit['id'],{}).get('evidence') == visit['evidence']:
                current_review[visit['id']] = reviews[visit['id']]
            media = visit.get('media',{})
            if media.get('status') == 'ready' and not (base / (visit['id']+'.mp4')).exists():
                visit['media'] = dict(media,status='expired')
        judged = [r for r in current_review.values() if r.get('purity') in ('clean','mixed') and r.get('wholeness') in ('whole','partial')]
        correct = sum(r['purity']=='clean' and r['wholeness']=='whole' for r in judged)
        data['quality'] = dict(data.get('quality',{}), verified_visits=len(judged), fully_correct=correct,
                               fully_correct_share=correct/len(judged) if judged else None)
        return jsonify(dict(data,review=current_review,replay=(base/'replay.mp4').is_file(),
                            interaction_review=interactions(base, pilot, data)))

    @app.post('/api/wholevisits/interaction-review')
    def interaction_review():
        body = request.get_json()
        if not isinstance(body, dict):
            abort(400)
        pilot = body.get('pilot', '')
        base = folder(body.get('day', ''), pilot)
        ident = visit_id(body.get('id', ''))
        with file_lock(base / 'interaction_review.lock'):
            data = read_json(base / 'index.json', None)
            if data is None:
                abort(404)
            current = interactions(base, pilot, data)
            if current is None:
                abort(404)
            if current['evidence'] != body.get('evidence'):
                abort(409)
            ids = {v['id'] for v in data['visits']}
            if ident not in ids:
                abort(404)
            old = current['visits'].get(ident, {})
            if body.get('revision', 0) != old.get('revision', 0):
                abort(409)
            try:
                value = normalize(body, ids - {ident}, current['clock'])
            except ValueError as exc:
                return jsonify(error=str(exc)), 400
            value['revision'] = old.get('revision', 0) + 1
            current['visits'][ident] = value
            path = base / 'interaction_review.json'
            versions = read_json(path, {}).get('versions', {})
            versions[current['evidence']] = current['visits']
            atomic_json(path, {'versions': versions})
        return jsonify(visit=value, score=compare(data, current['visits']))
    @app.get('/api/wholevisits/replay')
    def replay():
        pilot = request.args.get('pilot', '')
        if not pilot: abort(400)
        path = folder(request.args.get('day',''), pilot) / 'replay.mp4'
        if not path.is_file(): abort(404)
        return send_file(str(path), conditional=True)
    @app.get('/api/wholevisits/media')
    def media():
        base=folder(request.args.get('day',''), request.args.get('pilot','')); ident=visit_id(request.args.get('id',''))
        ext=request.args.get('ext')
        if ext not in ('mp4','gif'): abort(400)
        path=base/(ident+'.'+ext)
        if not path.exists(): abort(404)
        return send_file(str(path),conditional=True)
    @app.post('/api/wholevisits/review')
    def review():
        body=request.get_json();base=folder(body.get('day',''), body.get('pilot','')); ident=visit_id(body.get('id',''))
        current = next((v for v in read_json(base/'index.json',{}).get('visits',[]) if v['id']==ident),None)
        if current is None: abort(404)
        if body.get('evidence') != evidence(current): abort(409)
        values={'evidence':evidence(current)}
        for key,allowed in [('purity',('','clean','mixed','unsure')),('wholeness',('','whole','partial','unsure')),('interactions',('','correct','wrong','unsure'))]:
            value=body.get(key,'')
            if value not in allowed: abort(400)
            values[key]=value
        with file_lock(base/'whole_review.lock'):
            data=read_json(base/'whole_review.json',{});data[ident]=values;atomic_json(base/'whole_review.json',data)
        return jsonify(ok=True)
