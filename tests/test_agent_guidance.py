"""CPU checks for agent inputs and handoffs; no real policy, solver or UE."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from rac_harness.agent_session import briefing, ROAD_RULES
from rac_harness.agent_odometry import OdometryTrace
from rac_harness.agent_bridge import tools
from rac_harness.agent_adapter import configuration
from rac_harness.shared_trajectory_control import SharedTrajectoryController


def test_common_rules_task_thresholds_and_execution_modes():
    direct = briefing('vln','Go down the hall. Stop by the door.',100,scene_category='indoor',stop_radius_m=2.)
    hybrid = briefing('vln','Go down the hall. Stop by the door.',100,stop_radius_m=2.,execution='navdp')
    pg = briefing('pointgoal','',100)
    assert all(ROAD_RULES in text for text in (direct,hybrid,pg))
    assert all(word not in direct+hybrid for word in ('within 2 metres','UnrealZoo','endpoint is hidden','indoor','No person'))
    assert '10 seconds of simulated' in direct
    assert 'FORWARD 0.25m' in direct and 'WAIT' in direct
    assert 'FORWARD 0.25m' not in hybrid and 'WAIT' not in hybrid and 'CONTINUE' not in hybrid
    assert 'getpointgoal' not in direct+hybrid
    assert 'Arrival ends the task automatically' in pg and '0.5m and vertical' not in pg
    with pytest.raises(ValueError,match='scorer stop radius'):
        briefing('vln','Stop at the door.',100)
    assert {x['name'] for x in tools('vln','navdp')} == {'observe','point','turn','stop'}


def test_odometry_is_start_relative_and_never_adds_hidden_targets():
    trace = OdometryTrace()
    trace.append([1000,2000,100,0,90,0],0.,0)
    trace.append([1000,2100,200,0,180,0],.1,1)
    np.testing.assert_allclose(trace.rows[-1]['forward_left_up_m'],[1.,0.,1.],atol=1e-10)
    image,data = trace.render()
    assert image.size == (1024,1024) and len(data['rows']) == 2
    assert 'pointgoal_forward_left_up_m' not in data
    _,pg = trace.render(goal_cm=[1100,2100,100])
    np.testing.assert_allclose(pg['pointgoal_forward_left_up_m'],[1.,1.,0.],atol=1e-10)
    assert 'pointgoal_forward_left_up_m' not in trace.snapshot()
    with pytest.raises(ValueError,match='execution order'):
        trace.append([0,0,0,0,0,0],0.,0)


def test_odometry_plot_fits_far_traces_and_preserves_heading_and_scale():
    trace = OdometryTrace()
    trace.append([0,0,0,0,0,0],0.,0)
    trace.append([10000,10000,200,0,90,0],1.,1)
    image,data = trace.render()
    rgb = np.asarray(image)
    purple = np.all(rgb == (130,58,186),axis=-1)
    red = np.all(rgb == (207,62,62),axis=-1)
    py,px = np.where(purple[218:821,100:977]);px,py = px+100,py+218
    assert len(px) > 100 and abs(np.ptp(px)-np.ptp(py)) <= 5  # Equal units on both axes.
    # Geometry at the final pose: current heading is right, not the initial up direction.
    assert red[296,779] and not red[278,761]
    assert data['rows'][-1]['forward_left_up_m'] == [100.,-100.,2.]


def test_odometry_plot_separates_labels_at_coincident_start_and_goals():
    trace = OdometryTrace()
    trace.append([0,0,0,0,0,0],0.,0)
    rgb = np.asarray(trace.render(goal_cm=[0,0,0],local_goal_cm=[0,0,0])[0])
    # Each distinct label keeps its coloured outline away from the shared marker.
    for colour in ((40,98,186),(207,62,62),(165,99,16),(19,118,91)):
        mask = np.all(rgb == colour,axis=-1)
        mask[:218] = False
        mask[480:560,500:580] = False
        assert mask.sum() > 100


def test_goal_replacement_drains_and_invalidates_pending_output():
    c = object.__new__(SharedTrajectoryController)
    class Pending:
        def result(self, timeout):
            assert timeout == 7
            self.drained = True
    pending = Pending()
    c._plan_future = pending
    c.client = SimpleNamespace(timeout_s=7)
    c._pending = c._deferred_input = {'old_goal':True}
    c._installed,c._context_step,c._last_control_step = True,9,9
    c.invalidate_plan_for_new_goal()
    assert pending.drained and c._pending is c._plan_future is c._deferred_input is None
    assert not c._installed and c._next_request_step == 10 and c._last_control_step is None


def test_point_uses_its_recorded_camera_and_depth_and_rejects_stale_input():
    from rac_navbench.algorithm_source import add_algorithm_source
    add_algorithm_source()
    from rac_harness.geometry.pointgoal import camera_to_robot
    from rac_harness.agent_navdp import NavDPAgentController
    c = object.__new__(NavDPAgentController)
    c.last_observation_id,c.observation,c.observed_pose = 'obs_0',{'present':True},[0,0,32,0,0,0]
    camera = [0,0,70,-10,0,0]
    k = np.array([[320.,0.,319.5],[0.,320.,179.5],[0.,0.,1.]])
    transform = camera_to_robot(camera,c.observed_pose)
    u,v = np.meshgrid(np.arange(640),np.arange(360))
    rays = np.stack((u,v,np.ones_like(u)),axis=-1)@np.linalg.inv(k).T
    dz = rays@transform[2,:3]
    depth = np.divide(-.7,dz,out=np.zeros_like(dz),where=dz < -1e-6)
    c.observed_views = {'front':dict(camera_pose_cm_deg=camera,depth_m=depth,intrinsic=k)}
    c.config = {'robot':{'proxy_camera':{'runtime_calibration':{'proxy_geometry':{'collision_geometry':dict(
        half_height_cm=32,movement_settings=dict(MaxStepHeight=35,WalkableFloorAngle=45))}}}}}
    args = dict(observation_id='obs_0',view_id='front',u=320,v=250)
    point = c._point(args)
    assert point[0] > 35 and abs(point[2]) < 1e-6
    with pytest.raises(ValueError,match='current observation'):
        c._point(dict(args,observation_id='obs_old'))
    with pytest.raises(ValueError,match='outside the image'):
        c._point(dict(args,u=640))
    c.observed_views['front']['depth_m'] = np.zeros_like(depth)
    with pytest.raises(ValueError,match='invalid metric depth'):
        c._point(args)


@pytest.mark.parametrize(('period', 'expected'), [(.3, [0,3,12,15]), (None, [0,10,26,30])])
def test_hybrid_fixed_cadence_updates_before_arrival_and_preserves_history(tmp_path,monkeypatch,period,expected):
    from rac_harness import agent_navdp
    clients = []
    class Client:
        def __init__(self,*args):
            self.timeout_s,self.resets,self.goals = 5,0,[]
            clients.append(self)
        def reset(self,*args,**kwargs):
            self.resets += 1
            return {}
        def pointgoal_step(self,goal,*args):
            self.goals.append(np.asarray(goal).tolist())
            return dict(selected=np.zeros((1,24,3)),values=np.zeros((1,1)))
        def close(self):
            pass
    class Local:
        def __init__(self,config,episode,args,trace_path,**kwargs):
            assert episode == {'episode_seed':0,'robot':{'goal':[0.,0.,0.]}}
            self.camera_horizontal_fov_deg,self.kwargs,self.wants_rgb_context = 90.,kwargs,True
        def start(self):
            self.kwargs['reset_policy'](np.eye(3))
        def invalidate_plan_for_new_goal(self):
            pass
        def set_observation_time(self,now):
            self.now = now
        def update_context(self,depth,pose,humans,step,rgb_bgr=None):
            state = self.kwargs['extra_plan_state'](pose)
            self.kwargs['request_policy'](dict(step=step,observation_ready_ns=1,
                observation_sim_time_s=self.now,rgb_rgb=rgb_bgr,depth_m=depth,**state))
        def wait_for_pending_plan(self,*args):
            pass
        def get_action(self,*args):
            return ((0.,10.),0,0)
        def stop(self):
            self.kwargs['client'].close()
    monkeypatch.setattr(agent_navdp,'navdp_module',lambda:SimpleNamespace(NavDPHttpClient=Client))
    monkeypatch.setattr(agent_navdp,'SharedTrajectoryController',Local)
    monkeypatch.setattr(agent_navdp.NavDPAgentController,'_point',lambda self,a:np.array([float(a['u'])*100,0,32]))
    worker = tmp_path/'agent.py'
    worker.write_text('''import json,os
from urllib.request import Request,urlopen
def call(name,**arguments):
 r=Request(os.environ['SOCIALNAV_AGENT_ENDPOINT'],data=json.dumps(dict(name=name,arguments=arguments)).encode(),headers={'Authorization':'Bearer '+os.environ['SOCIALNAV_AGENT_TOKEN']})
 with urlopen(r,timeout=10) as response: result=json.load(response)
 assert not result.get('isError'),result
 return result
for u in (5,6):
 obs=call('observe'); ident=json.loads(obs['content'][0]['text'])['observation_id']
 call('point',observation_id=ident,view_id='front',u=u,v=250)
call('observe');call('turn',direction='TURN_LEFT')
obs=call('observe');ident=json.loads(obs['content'][0]['text'])['observation_id']
call('point',observation_id=ident,view_id='front',u=7,v=250)
call('observe');call('stop')
''')
    settings = dict(task_type='vln',model='fixture',harness='fixture',command=[sys.executable,str(worker)],
        timeout_s=5,execution='navdp',sensors=dict(observation_dt_s=.1,views=[dict(
            name='front',width=640,height=360,hfov_deg=90.,yaw_deg=0,pitch_deg=0,depth=True)]))
    if period is not None:
        settings['system2_period_sim_s'] = period
    path = tmp_path/'agent.json';path.write_text(json.dumps(settings))
    assert configuration(SimpleNamespace(agent_config=path)) == settings
    args = SimpleNamespace(agent_config=path,server_port=12345,server_timeout_s=5,
        _agent_task=dict(instruction='Go down the hall. Stop at the door.',scene_category='indoor',
            stop_context='indoor',protocol_version='vln_instruction_arrival_v2'))
    c = agent_navdp.NavDPAgentController(dict(keyboard_control={},episode={'max_steps':40},robot={}),
        {'robot':{'goal':[99999,88888,77777]}},args,tmp_path/'logs/trace.jsonl')
    c.rig = SimpleNamespace(capture=lambda:{'front':dict(rgb=np.zeros((360,640,3),np.uint8),
        depth_m=np.ones((360,640)),intrinsic=np.eye(3).tolist(),geometry=settings['sensors']['views'][0],capture={})})
    c.recorder = SimpleNamespace(log_event=lambda event:None)
    c.start()
    try:
        c.set_initial_pose([0,0,32,0,0,0])
        while not c.over:
            c.get_action(None)
            c.set_observation_time((c.steps+1)*.1)
            c.update_context(np.ones((360,640))*100,[0,0,32,0,0,0],[],c.steps,
                rgb_bgr=np.zeros((360,640,3),np.uint8))
            c.wait_for_pending_plan(c.steps,c.pose)
        assert c.stopped and c.steps == expected[-1]
    finally:
        c.stop()
    events = [json.loads(x) for x in (tmp_path/'logs/trace.jsonl').read_text().splitlines()]
    replaced = [x for x in events if x['event']=='local_goal_replaced']
    assert [x['public_step'] for x in replaced] == expected[:-1]
    assert replaced[1]['previous_remaining_m'] == 5.  # Goal replaced before arrival.
    assert clients[0].resets == 1 and {round(g[0]) for g in clients[0].goals} == {5,6,7}
    prompt = (tmp_path/'logs/agent_session/prompt.txt').read_text()
    assert f'every {period or 1:g} s of simulation time' in prompt
    records = [json.loads(x) for x in (tmp_path/'logs/policy_calls.jsonl').read_text().splitlines()]
    assert any(r['role']=='s1' for r in records) and any(r['role']=='s2' for r in records)
    assert all(not r['is_decision'] and r['parent_call_id'] for r in records if r['role']=='s1')
    for p in (tmp_path/'logs/agent_observations').glob('*_odometry.json'):
        assert 'pointgoal_forward_left_up_m' not in json.loads(p.read_text())
