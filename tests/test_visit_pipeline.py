import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'multicam'))
import visits_build as vb
import night_visits as nv


def node(key,start,end,point=(0.,0.),embedding=(1.,0.)):
    return dict(key=key,clip=key.split(':')[0],t=np.array([start,end]),xy=np.array([point,point]),
                embedding=np.array(embedding),model='osnet')


def test_seams_reject_ambiguous_and_missing_appearance():
    a=node('a:1',0,600);b=node('b:1',600,1200)
    groups,links=vb.join_windows([a,b]);assert len(groups)==1 and len(links)==1
    c=node('b:2',600,1200)
    groups,links=vb.join_windows([a,b,c]);assert len(groups)==3 and not links
    b['embedding']=np.array([])
    assert len(vb.join_windows([a,b])[0])==2


def test_same_window_never_merged_and_impossible_walk_rejected():
    a=node('a:1',0,10);b=node('a:2',11,20)
    assert not vb.join_windows([a,b])[1]
    b=node('b:1',10,20,(10.,0.))
    assert not vb.join_windows([a,b])[1]


def test_anchor_one_to_one_ambiguity_and_distance():
    door=dict(door_a=[0,0],door_b=[1,0])
    a=node('a:1',10,20)
    event=dict(kind='in',seconds=10,key='e',clock='2026-10-15T00:00:10')
    assert vb.anchor([[a]],[event],'in',door)[0]['key']=='e'
    assert not vb.anchor([[a],[a]],[event],'in',door)
    assert not vb.anchor([[node('b:1',10,20,(5.,5.))]],[event],'in',door)


def test_no_smoothing_through_recording_holes():
    a=node('a:1',0,10);a['t']=np.array([0.,.2,10.,10.2]);a['xy']=np.zeros((4,2))
    t,xy=vb.trajectory([a]);assert not np.any((t>.3)&(t<9.9))


def test_night_waits_for_recording_date(monkeypatch):
    monkeypatch.setattr(nv,'DAY','20261015');monkeypatch.setattr(nv,'SPAN','13:01-17:00')
    assert not nv.night(datetime(2026,10,15,8,22))
    assert nv.night(datetime(2026,10,15,21,5))
    assert nv.night(datetime(2026,10,16,8,22))
    assert not nv.night(datetime(2026,10,16,12))


def test_page_validates_paths_and_persists_separate_review(tmp_path):
    from flask import Flask
    from visit_whole_page import register
    from storage import atomic_json
    app=Flask(__name__);register(app,lambda:tmp_path)
    atomic_json(tmp_path/'data/visits/20261015/index.json',dict(day='20261015',visits=[dict(id='v_a_1')]))
    client=app.test_client()
    assert client.get('/api/wholevisits?day=../').status_code==400
    assert client.get('/api/wholevisits?day=20261015').status_code==200
    assert client.post('/api/wholevisits/review',json=dict(day='20261015',id='v_a_1',purity='clean',evidence=client.get('/api/wholevisits?day=20261015').json['visits'][0]['evidence'])).status_code==200
    assert client.get('/api/wholevisits?day=20261015').json['review']['v_a_1']['purity']=='clean'
    assert client.post('/api/wholevisits/review',json=dict(day='20261015',id='v_a_1',purity='clean',evidence='stale')).status_code==409


def test_customer_recording_grace_roles_restarts_and_idle():
    from customer_recording import state
    staff=[dict(t=10,kind='in',role='staff')]
    assert not state(staff,11)['record']
    events=staff+[dict(t=20,kind='in',role='customer')]
    assert state(events,21)['customers']==1
    assert state(events+events,21)['customers']==1
    assert not state(events,2720)['record']
    events.append(dict(t=30,kind='out',role='customer'))
    assert state(events,89)['record']
    assert not state(events,90)['record']
    assert not state([dict(t=30,kind='out',role='customer')],31)['record']
    assert not state([dict(t=20,kind='in',role=None)],21)['record']


def test_managed_recorder_finalizes_mp4_on_stop(monkeypatch,tmp_path):
    import importlib.util, io
    spec=importlib.util.spec_from_file_location('raw_record',Path(__file__).resolve().parents[1]/'jobs/raw_recorder.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    monkeypatch.setattr(mod,'OUT',str(tmp_path));monkeypatch.setattr(mod,'log',lambda *a:None)
    monkeypatch.setattr(mod,'capture_has_space',lambda:True)
    stopped=[False];monkeypatch.setattr(mod,'stop_requested',lambda:stopped[0])
    monkeypatch.setattr(mod.time,'sleep',lambda t:stopped.__setitem__(0,True))
    class Sink(io.BytesIO):
        def close(self): self.saved=self.getvalue();super().close()
    class Process:
        def __init__(self): self.stdin=Sink();self.stderr=io.BytesIO();self.terminated=False
        def poll(self): return None
        def wait(self,timeout): return 0
        def terminate(self): self.terminated=True
    proc=Process()
    monkeypatch.setattr(mod.subprocess,'Popen',lambda *a,**kw:proc)
    from datetime import timedelta
    mod.record_one_day('ffmpeg','rtsp://test',datetime.now()+timedelta(seconds=60))
    assert proc.stdin.saved==b'q\n'
    assert not proc.terminated


def test_keeper_exempts_only_authorized_night_child(monkeypatch):
    import ast, os, psutil
    path=Path(__file__).resolve().parents[1]/'multicam/keeper.py'
    tree=ast.parse(path.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='authorized_visit_worker')
    ns={'datetime':datetime,'os':os,'ROOT':'/store'}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
    marker=[True]
    class Parent:
        def cmdline(self):return ['python','night_visits.py']
        def cwd(self):return '/store'
    class Worker:
        def environ(self):return {'RA_VISITS_NIGHT':'1'} if marker[0] else {}
        def parents(self):return [Parent()]
    monkeypatch.setattr(psutil,'Process',lambda pid:Worker())
    check=ns['authorized_visit_worker']
    assert check(123,datetime(2026,10,18,22))
    assert not check(123,datetime(2026,10,19,9,30))
    assert not check(123,datetime(2026,10,19,13))
    marker[0]=False
    assert not check(123,datetime(2026,10,18,22))


def test_build_keeps_door_evidence_and_does_not_claim_verification(tmp_path):
    from storage import atomic_json
    import json
    base=tmp_path/'data/raw_clips/w1';base.mkdir(parents=True)
    atomic_json(base/'people_yolo26x-seg.json',dict(start='2026-10-15T13:00:00',people=[dict(id=0,t=[10,10.2,19.8,20],xy=[[0,0]]*4,cams=['cam1'],height_m=1.7)]))
    atomic_json(base/'meta_yolo26x-seg.json',dict(seconds=600))
    atomic_json(tmp_path/'data/plan_door.json',dict(door_a=[0,0],door_b=[1,0]))
    live=tmp_path/'data/live';live.mkdir(parents=True)
    events=[dict(engine='doorseg_c+zones',t=1,kind='in',clock='2026-10-15T13:00:10',role='customer'),dict(engine='doorseg_c+zones',t=2,kind='out',clock='2026-10-15T13:00:20',role='customer')]
    (live/'events_cam1.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
    result=vb.build('20261015',root=tmp_path,media=False)
    v=result['visits'][0]
    assert v['door_bounded'] and v['role']=='customer'
    assert v['status']=='candidate' and not v['owner_verified']
    assert len(v['coverage_gaps'])==1
    assert v['zones']==[] and result['quality']['verified_visits']==0


def test_media_retention_preserves_owner_labels_and_unrelated_files(tmp_path):
    from storage import atomic_json
    from visit_media import prune_media
    base=tmp_path/'data/visits/20260901';base.mkdir(parents=True)
    atomic_json(base/'index.json',dict(visits=[dict(id='v_w_1',media=dict(mp4='v_w_1.mp4',gif='v_w_1.gif'))]))
    for name in ['v_w_1.mp4','v_w_1.gif','owner.mp4','people_answers.json','whole_review.json']:
        (base/name).write_text('preserve')
    assert prune_media(tmp_path,datetime(2026,10,18))==2
    assert (base/'owner.mp4').exists() and (base/'people_answers.json').exists()
    assert (base/'whole_review.json').exists() and (base/'index.json').exists()


def test_video_preflight_rejects_unreadable_segments_and_missing_start(monkeypatch):
    import rawsource,cv2
    from datetime import timedelta
    start=datetime(2026,10,15,13)
    records=[('good',start),('good2',start+timedelta(minutes=15))]
    monkeypatch.setattr(rawsource,'segments',lambda cam,day:records)
    class Capture:
        def __init__(self,path): self.path=path
        def get(self,key):return -1 if self.path=='bad' else 22500
        def isOpened(self):return self.path!='bad'
        def release(self):pass
    monkeypatch.setattr(cv2,'VideoCapture',Capture)
    assert nv.coverage('20261015',start+timedelta(minutes=10),600) is None
    records[1]=('bad',start+timedelta(minutes=15))
    assert 'no readable' in nv.coverage('20261015',start+timedelta(minutes=10),600)
    assert 'no readable' in nv.coverage('20261015',start-timedelta(seconds=1),600)


def test_visit_crop_uses_full_camera_coordinates():
    from visit_media import portrait
    raw=np.zeros((1440,2560,3),np.uint8)
    raw[300:700,800:1200]=[0,255,0]
    image=portrait(raw,np.array([900,400,1100,600]))
    assert image.shape==(480,360,3)
    assert image[240,180].tolist()==[0,255,0]


def test_interaction_does_not_lengthen_contact_with_repeated_gaps():
    from visit_traj import interactions
    t = np.round(np.arange(0, 16.2, .2), 1)
    points = np.zeros((len(t), 2))
    still = np.zeros(len(t))
    intermittent = np.where(t % 2 < .4, 0., 1.)
    assert interactions((t, points, still), {'s': (t, points, intermittent)}) == []
    episode, = interactions((t, points, still), {'s': (t, points, still)})
    assert (episode['start'], episode['end'], episode['near_seconds']) == (0., 16., 16.)


def test_interaction_bridge_requires_sustained_contact_on_both_sides():
    from visit_traj import interactions

    times = np.round(np.arange(0, 25, .2), 1)
    points = np.zeros((len(times), 2))
    still = np.zeros(len(times))

    def passages(intervals):
        near = np.logical_or.reduce([(times >= a) & (times <= b) for a, b in intervals])
        staff = {'s': (times, points, np.where(near, 0., 1.))}
        return staff

    customer = (times, points, still)
    intermittent = passages([(0, 3.6), (6.4, 7.2), (9.2, 9.6), (12, 18.4)])
    assert len(interactions(customer, intermittent)) == 1
    assert interactions(customer, intermittent, bridge_support_s=2) == []
    short = interactions(customer, intermittent, min_s=6, bridge_support_s=2)
    assert [(e['start'], e['end']) for e in short] == [(12, 18.4)]

    pause = passages([(0, 6), (7.6, 14)])
    revised, = interactions(customer, pause, bridge_support_s=2)
    assert (revised['start'], revised['end'], revised['near_seconds']) == (0, 14, 12.6)


def test_pilot_keeps_indoor_staff_and_review_separate(tmp_path):
    from flask import Flask
    from storage import atomic_json
    from visit_whole_page import register

    day = '20261118'
    clip = f'cam2_pilot_{day}_1414_1417'
    base = tmp_path / 'data/raw_clips' / clip
    atomic_json(base / 'people_yolo26x-seg.json', {
        'start': '2026-11-18T14:14:00',
        'people': [{'id': 1, 't': [1, 1.2, 1.4], 'xy': [[1, 0]] * 3, 'cams': ['cam2']}],
    })
    atomic_json(base / 'visit_roles.json', {'people': {'1': {'role': 'staff', 'views': 5}}})
    atomic_json(tmp_path / 'data/plan_door.json', {'door_a': [0, 0], 'door_b': [1, 0]})
    manifest = vb.build(day, root=tmp_path, media=False, clip=clip)
    visit, = manifest['visits']
    assert visit['role'] == 'staff'
    assert visit['role_source'] == 'masked_track'
    assert visit['cameras'] == ['cam2']
    assert not visit['door_bounded']
    assert vb.load_windows(day, tmp_path) == ([], [])

    app = Flask(__name__)
    register(app, lambda: tmp_path)
    client = app.test_client()
    assert client.get(f'/api/wholevisits?day={day}').status_code == 404
    assert client.get(f'/api/wholevisits?day={day}&pilot={clip}').json['visits'][0]['id'] == visit['id']
    assert client.get(f'/api/wholevisits?day={day}&pilot=../{clip}').status_code == 400


def test_unanchored_customer_requires_sustained_indoor_observations():
    door = {'door_a': [0, 0], 'door_b': [1, 0], 'inside': [0, 2]}
    track = {
        'role_model': {'role': 'unknown', 'score': .2, 'views': 4, 'staff_votes': 0, 'cameras': ['cam2']},
        'staff_threshold': .45,
        't': np.arange(0, 12.5, .5),
        'xy': np.tile([0., 2.], (25, 1)),
    }
    assert vb.interior_role([track], door) == 'customer'
    assert vb.interior_role([dict(track, xy=-track['xy'])], door) == 'unknown'
    assert vb.interior_role([dict(track, t=track['t'] * 2, xy=track['xy'])], door) == 'customer'
    assert vb.interior_role([dict(track, t=np.arange(25.) * 2, xy=np.r_[track['xy'][:8], -track['xy'][8:]])], door) == 'unknown'


def test_door_crops_resolve_two_entries_with_ambiguous_geometry():
    door = {'door_a': [0, 0], 'door_b': [1, 0]}
    groups = [[dict(node(f'x:{ident}', 0, 20), cams=['cam1'],
                    observations=np.array([[10, .5, 0, 1]]))]
              for ident in (2, 3)]
    events = [{'kind': 'in', 'key': key, 'seconds': 10} for key in ('a', 'b')]
    scores = {'a': {'2': .89, '3': .41}, 'b': {'2': .38, '3': .93}}
    assert vb.anchor(groups, events, 'in', door) == {}
    anchors = vb.anchor(groups, events, 'in', door, scores)
    assert [(anchors[k]['key'], anchors[k]['match']) for k in (0, 1)] == [('a', 'appearance'), ('b', 'appearance')]
    assert vb.anchor(groups, events, 'in', door, {'a': {'2': .89, '3': .87}}) == {}


def test_paired_split_requires_reciprocal_evidence_and_preserves_observations():
    from imtrack import split_paired_changes

    times = np.arange(48) / 3
    boxes = np.tile([10, 10, 50, 110], (len(times), 1))
    detections = np.r_[np.c_[times, boxes], np.c_[times, boxes + [20, 0, 20, 0]]]
    tracks = [np.arange(48), np.arange(48, 96)]
    first = np.where(times < 8, 0, 1)
    embeddings = np.eye(2)[np.r_[first, 1-first]]
    clean = np.ones(len(detections), bool)
    features = np.empty((len(detections), 0))
    result = split_paired_changes(detections, features, tracks, embeddings, clean, fps=3)
    assert len(result) == 4
    assert np.array_equal(np.concatenate(result), np.arange(96))
    assert all(len(np.unique(embeddings[piece], axis=0)) == 1 for piece in result)

    embeddings[tracks[1]] = [0, 1]
    result = split_paired_changes(detections, features, tracks, embeddings, clean, fps=3)
    assert len(result) == 2


def test_interaction_review_scores_only_reviewed_time_and_keeps_track_versions(tmp_path):
    from flask import Flask
    from storage import atomic_json, read_json
    from visit_whole_page import register

    day = '20261118'
    pilot = f'cam2_pilot_{day}_1339_1348'
    folder = tmp_path / 'data/visits' / day / 'pilots' / pilot
    path = folder / 'index.json'
    manifest = {'day': day, 'coverage': [{'clip': pilot, 'start': 100, 'seconds': 60}], 'visits': [
        {'id': 'v_customer', 'trajectory': [[100, 0, 0]], 'interactions': [
            {'staff': 'v_staff', 'start': 112, 'end': 122},
            {'staff': 'v_staff', 'start': 134, 'end': 139},
            {'staff': 'v_staff', 'start': 151, 'end': 159},
        ]},
        {'id': 'v_staff', 'trajectory': [[100, 1, 1]]},
    ]}
    atomic_json(path, manifest)
    (folder / 'replay.mp4').touch()
    app = Flask(__name__)
    register(app, lambda: tmp_path)
    client = app.test_client()
    get = f'/api/wholevisits?day={day}&pilot={pilot}'
    post = '/api/wholevisits/interaction-review'
    status = client.get(get).json['interaction_review']
    hint = {'suggested': True, 'customer': 'v_customer', 'staff': 'v_staff', 'start': 110, 'end': 118}
    atomic_json(folder / 'short_contacts.json', {'evidence': status['evidence'], 'episodes': [hint]})
    assert client.get(get).json['interaction_review']['short_contacts'] == [hint]
    body = dict(day=day, pilot=pilot, id='v_customer', evidence=status['evidence'], revision=0,
                start=108, end=145, reviewed=True, episodes=[
                    {'staff': 'v_staff', 'start': 110, 'end': 124},
                    {'staff': None, 'start': 130, 'end': 140},
                ])
    scored = client.post(post, json=body)
    assert scored.status_code == 200
    score = scored.json['score']
    assert (score['tp'], score['fp'], score['fn']) == (1, 1, 1)
    assert (score['start_mae_s'], score['end_mae_s'], score['duration_mae_s']) == (2, 2, 4)
    assert client.post(post, json=body).status_code == 409
    assert client.post(post, json=dict(body, revision=1, episodes=[{'staff':'v_customer','start':110,'end':120}])).status_code == 400
    manifest['visits'][0]['interactions'] = []
    atomic_json(path, manifest)
    assert client.get(get).json['interaction_review']['score']['fn'] == 2
    manifest['visits'][0]['trajectory'][0][1] = .2
    atomic_json(path, manifest)
    revised = client.get(get).json['interaction_review']
    assert revised['stale'] and revised['visits'] == {}
    assert revised['short_contacts'] == []
    assert client.post(post, json=dict(body, evidence=revised['evidence'], episodes=[])).status_code == 200
    assert len(read_json(folder / 'interaction_review.json')['versions']) == 2


def test_short_contact_reach_checks_direction_and_missing_landmarks():
    from visit_short_contacts import reach

    buyer = np.zeros((17, 3))
    seller = np.zeros((17, 3))
    buyer[5:7] = [[10, 1, .9], [10, -1, .9]]
    seller[[5, 7, 9]] = [[0, 0, .9], [4, 0, .9], [8, 0, .9]]
    assert reach(buyer, seller, 10) is True
    seller[7, 0] = 9
    assert reach(buyer, seller, 10) is False
    seller[9, 2] = .1
    assert reach(buyer, seller, 10) is None


@pytest.mark.parametrize('delay', [0., .72])
def test_track_repair_preserves_detections_and_rejects_ambiguous_roles(delay):
    from visit_repair import repair_people
    people, rows, vectors = [], [], []

    switch_at = round(10.08 + delay, 2)

    def track(ident, start, end, before, after=None):
        times = np.round(np.arange(start, end, .36), 2).tolist()
        sources = []
        for t in times:
            customer = before if after is None or t < switch_at else after
            x = 50 if customer else 110
            box = [x, 0, x + 70, 110]
            sources.append({'cam': 'cam2', 't': t, 'raw_t': t, 'box': box})
            rows.append([t, *box])
            vectors.append([1., 0.] if customer else [0., 1.])
        people.append(dict(id=ident, cams=['cam2'], t=times, xy=[[0, 0]] * len(times),
                           sources=sources, observations=[[t, 0, 0, 1] for t in times]))

    track(0, 0, 10.08, False)
    track(2, 0, 5.04, True)
    track(6, 5.04, 16, True, False)
    track(10, 10.08, 16, False, True)
    models = {'threshold': .45, 'people': {
        '0': {'role': 'staff', 'score': .7, 'views': 6},
        '2': {'score': .2, 'views': 6},
        '6': {'mixed': True, 'timeline': [['cam2', 8, .2], ['cam2', 12, .7]]},
        '10': {'score': .2, 'views': 6},
    }}
    data = [{'cam2': np.asarray(rows)}, {'cam2': np.asarray(vectors)}, {'cam2': np.ones(len(rows), bool)}]
    revised, changes = repair_people(people, models, *data)
    assert [p['id'] for p in revised] == [0, 2]
    assert changes[0]['at'] == switch_at
    assert changes[0]['proposal_at'] == 10.08
    before = {(s['t'], tuple(s['box'])) for p in people for s in p['sources']}
    after = {(s['t'], tuple(s['box'])) for p in revised for s in p['sources']}
    assert before == after
    models['people']['6']['mixed'] = False
    assert repair_people(people, models, *data) == (people, [])
