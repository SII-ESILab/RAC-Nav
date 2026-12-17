"""Frozen phase animation/prop commands, independent of robot behavior."""
from copy import deepcopy
import json


def command_succeeded(reply):
    if reply is None or str(reply).strip().lower().startswith('error'):
        return False
    try:
        value = json.loads(reply) if isinstance(reply, str) else reply
    except (ValueError, TypeError):
        return True
    return not (isinstance(value, dict) and value.get('ReturnValue') is False)


def visibility_command(name, hidden):
    return f'vreflect {name} CALL_JSON SetActorHiddenInGame ' + json.dumps(
        {'bNewHidden': hidden}, separators=(',', ':'))


def seated_control_fields(rig, name):
    # shortcut: pinned packaged graph; replace with an official seated-IK switch when available.
    expected={'AnimGraphNode_ModifyBone':'pelvis','AnimGraphNode_ModifyBone_1':'foot_r',
        'AnimGraphNode_ModifyBone_2':'foot_l','AnimGraphNode_ModifyBone_3':'Root',
        'AnimGraphNode_LegIK':None,'AnimGraphNode_LegIK_1':None}
    fields={}
    for node,bone in expected.items():
        field='Mesh.AnimScriptInstance.'+node
        value=json.loads(rig.request(f'vreflect {name} get {field}'))['value']
        if bone and value['BoneToModify']['BoneName']!=bone:
            raise RuntimeError('Unrecognized seated locomotion graph; refuse to alter it')
        fields[field+'.AlphaInputType']=value['AlphaInputType']
        fields[field+'.bAlphaBoolEnabled']=value['bAlphaBoolEnabled']
    field='Mesh.AnimScriptInstance.AnimGraphNode_RotateRootBone.YawScaleBiasClamp'
    value=json.loads(rig.request(f'vreflect {name} get {field}'))['value']
    for key in ('Scale','Bias'):
        if type(value.get(key)) not in (int,float):
            raise RuntimeError('Unrecognized seated root-yaw controls')
        fields[field+'.'+key]=value[key]
    return fields


def loop_native_montage(rig, name, animation):
    instance=json.loads(rig.request(f'vreflect {name} get Mesh.AnimScriptInstance'))['value']
    if rig.call(instance['name'],'GetOwningActor')['ReturnValue']['name']!=name:
        raise RuntimeError('Animation instance resolved to another actor')
    montage=rig.call(name,'GetCurrentMontage')['ReturnValue']
    if not isinstance(montage,dict) or montage.get('name')!='AM_'+animation:
        raise RuntimeError('Requested native montage is not active')
    section=rig.call(instance['name'],'Montage_GetCurrentSection',Montage=montage['path'])['ReturnValue']
    if not section or section=='None':raise RuntimeError('Montage has no loopable section')
    rig.call(instance['name'],'Montage_SetNextSection',SectionNameToChange=section,
        NextSection=section,Montage=montage['path'])
    return dict(animation_instance=instance,montage=montage,loop_section=section)


class FrozenActivityReplay:
    """Replay authored phases; new candidates may opt into seated and loop_animation.

    Seated locomotion controls restore on phase exit or absence. Legacy phases
    without these flags keep their animation and prop command sequence.
    """
    def __init__(self, rig, actors, names, *, source_sha256):
        if len(actors) != len(names):
            raise ValueError('activity actor/name counts differ')
        self.actors = [dict(id=a['id'],source_actor_id=a.get('source_actor_id',a['id']),
            activity=deepcopy(a.get('activity',{}))) for a in actors]
        self.names = list(names)
        for actor in actors:
            for phase in actor.get('activity',{}).get('phases',[]):
                if any(key in phase and not isinstance(phase[key],bool) for key in ('seated','loop_animation')):
                    raise ValueError('Phase adaptation flags must be boolean')
                if phase.get('seated') and (phase.get('animation') not in {'Sitting','Sitting3','DrinkCoffy'} or phase.get('kind') in {'approach','departure','shared_walk','passage'}):
                    raise ValueError('Seated correction requires an approved stationary seated phase')
                if phase.get('loop_animation') and not phase.get('animation'):
                    raise ValueError('Looped phase requires a native animation')
        self.rig = rig
        self.holds = {}
        self.seated_yaw_bias = [0.] * len(actors)
        self.seated_controls = [
            seated_control_fields(rig,n) if any(p.get('seated') for p in a.get('activity',{}).get('phases',[])) else {}
            for a,n in zip(actors,names)]
        self.props = []
        self.previous = [None] * len(actors)
        self.ticks = 0
        self.failures = []
        bindings, initial = [], []
        for actor, name in zip(self.actors, names):
            phase_props = {}
            shared_props = {}
            for index, phase in enumerate(actor.get('activity', {}).get('phases', [])):
                attached = []
                for prop_index, prop in enumerate(phase.get('props', [])):
                    binding_id = prop.get('binding_id')
                    if binding_id is not None:
                        if not isinstance(binding_id, str) or not binding_id:
                            raise ValueError('prop binding_id must be a nonempty string')
                        if binding_id in shared_props:
                            prop_name, previous_prop = shared_props[binding_id]
                            if prop != previous_prop:
                                raise ValueError('prop binding_id cannot change its attachment')
                            attached.append(prop_name)
                            continue
                    prop_name = f'{name}_Activity_{index}_Prop_{prop_index}'
                    begin = len(rig.commands)
                    rig.attach(name, prop_name, prop['asset'], prop['socket'],
                        prop['location'], prop['rotation'], prop.get('scale', 1.))
                    if prop.get('world_upright') is True:
                        rig.request(f'vreflect {prop_name} set RootComponent.bAbsoluteRotation true')
                        rig.request(f'vset /object/{prop_name}/rotation 0 0 0')
                        if json.loads(rig.request(f'vreflect {prop_name} get RootComponent.bAbsoluteRotation'))['value'] is not True:
                            raise RuntimeError('Held prop did not retain absolute world rotation')
                    rig.call(prop_name, 'SetActorHiddenInGame', bNewHidden=True)
                    initial.extend(deepcopy(rig.commands[begin:]))
                    attached.append(prop_name)
                    if binding_id is not None:
                        shared_props[binding_id] = (prop_name, deepcopy(prop))
                phase_props[index] = attached
            self.props.append(phase_props)
            bindings.append(dict(actor_id=actor.get('source_actor_id', actor['id']),
                world_actor_id=actor['id'], native_actor_name=name,
                phases=[dict(phase_index=i,animation=p.get('animation'),
                    prop_names=list(phase_props[i]),props=deepcopy(p.get('props',[])))
                    for i,p in enumerate(actor.get('activity',{}).get('phases',[]))]))
        self.metadata = dict(schema='frozen_activity_replay_v1', source_sha256=source_sha256,
            actor_phase_bindings=bindings, initial_prop_results=initial,
            ue_visual_validation='pending', passed=True)

    def restart_before_navigation(self):
        """Restart calibrated montages at the authored zero once navigation is paused."""
        for state in self.previous:
            if state is not None:
                state['token'] = None

    def prepare(self, timestamp_s, active):
        if len(active) != len(self.actors):
            raise ValueError('activity presence count differs')
        commands, states = [], []
        for index, (actor, name, present) in enumerate(zip(self.actors, self.names, active)):
            activity = actor.get('activity', {})
            found = [(i, p) for i, p in enumerate(activity.get('phases', []))
                if p['start_time_s'] <= timestamp_s < p['end_time_s']]
            if len(found) > 1:
                raise ValueError('frozen activity phases overlap')
            phase_index, phase = found[0] if found else (None, {})
            animation = phase.get('animation') if present else None
            visible = (self.props[index].get(phase_index, [])
                       if present and (animation or phase.get('props_visible') is True) else [])
            token = (bool(present), phase_index, animation)
            transition = []
            previous = self.previous[index]
            if previous is None or previous['token'] != token:
                if previous is not None and previous['animation_commanded_active']:
                    if previous.get('seated'):
                        if str(self.rig.request('vget /action/game/is_paused')).strip().lower()!='true':
                            raise RuntimeError('Seated transitions require a paused world')
                        mode=json.loads(self.rig.request(f'vreflect {name} get CharacterMovement.MovementMode'))['value']
                        collision=json.loads(self.rig.request(f'vreflect {name} CALL_JSON GetActorEnableCollision {{}}'))['ReturnValue']
                        if type(collision) is not bool or not isinstance(mode,str):
                            raise RuntimeError('Cannot preserve seated physical state')
                        transition.append(f'vreflect {name} CALL_JSON SetActorEnableCollision '+json.dumps(
                            {'bNewActorEnableCollision':False},separators=(',',':')))
                    transition.append(f'vbp {name} stop_social_anim_montage')
                    if previous.get('seated'):
                        # Native stop switches to walking, which can lift a capsule onto its chair even while paused.
                        transition.append(f'vreflect {name} set CharacterMovement.MovementMode {mode}')
                        transition.append(f'vreflect {name} CALL_JSON SetActorEnableCollision '+json.dumps(
                            {'bNewActorEnableCollision':collision},separators=(',',':')))
                seated=bool(present and phase.get('seated'))
                was_seated=bool(previous and previous.get('seated'))
                if seated!=was_seated:
                    for field,value in self.seated_controls[index].items():
                        if seated and field.endswith('YawScaleBiasClamp.Bias'):
                            target=self.seated_yaw_bias[index]
                        elif seated and field.endswith('YawScaleBiasClamp.Scale'):
                            target=0.
                        else:
                            target=('Bool' if field.endswith('AlphaInputType') else False) if seated else value
                        text=str(target).lower() if isinstance(target,bool) else str(target)
                        transition.append(f'vreflect {name} set {field} {text}')
                old_visible = previous['visible_prop_names'] if previous else []
                transition.extend(visibility_command(p, True) for p in old_visible if p not in visible)
                transition.extend(visibility_command(p, False) for p in visible if p not in old_visible)
                if animation:
                    transition.append(f'vbp {name} set_social_anim {animation}')
            commands.extend(transition)
            states.append(dict(actor_id=actor.get('source_actor_id', actor['id']),
                world_actor_id=actor['id'], category=activity.get('category', 'passage'),
                activity_id=activity.get('id','passage'),
                phase_index=phase_index, phase=phase.get('kind', 'passage') if present else 'absent',
                present=bool(present), animation=animation, seated=bool(present and phase.get('seated')),
                loop_animation=bool(phase.get('loop_animation') and animation),
                animation_commanded_active=bool(animation), visible_prop_names=list(visible),
                token=token, transition_commands=transition))
        return commands, states

    def record(self, states, commands, replies, *, step, timestamp_s):
        results = dict(zip(commands, replies))
        actors, passed = [], True
        for index, state in enumerate(states):
            state = deepcopy(state)
            transition = [dict(command=c, response=results.get(c)) for c in state['transition_commands']]
            acknowledged = all(command_succeeded(r['response']) for r in transition)
            if not transition and self.previous[index] is not None:
                acknowledged = self.previous[index]['command_acknowledged']
            state['transition_commands'] = transition
            state['command_acknowledged'] = acknowledged
            passed &= acknowledged
            if acknowledged and state['loop_animation'] and any(r['command'].startswith('vbp ') and ' set_social_anim ' in r['command'] for r in transition):
                self.holds[index]=loop_native_montage(self.rig,self.names[index],state['animation'])
            if acknowledged:
                self.previous[index] = deepcopy(state)
            else:
                self.failures.append(dict(step=step, actor_id=state['actor_id'], transition_commands=transition))
            state.pop('token')
            actors.append(state)
        self.ticks += 1
        return dict(schema='frozen_activity_replay_tick_v1',step=step,time_s=float(timestamp_s),
            actors=actors,passed=bool(passed))

    def summary(self):
        return dict(self.metadata,ticks=self.ticks,passed=not self.failures,failures=deepcopy(self.failures))
