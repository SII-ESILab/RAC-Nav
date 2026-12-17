"""Package-declared Unitree visuals on the existing calibrated navigation actor."""
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

VERSION = 'unitree_visual_only_v1'
G1_ASSET = '/Game/robot-humanoid-unitree-g1/BP_UnitreeG1.BP_UnitreeG1'


def stage_visual_assets(package, go2_assets, wheel_assets=None, *, go2_compact_capsule=False):
    """Copy only runtime geometry, its source record and license, never a cache path."""
    package, source = Path(package), Path(go2_assets)
    target = package/'robot_visuals/go2'
    target.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ('standing_visual.npz', 'visual_manifest.json', 'LICENSE'):
        shutil.copyfile(source/name, target/name)
        files['robot_visuals/go2/'+name] = hashlib.sha256((target/name).read_bytes()).hexdigest()
    config = dict(version=VERSION, files=files, robots={
        'unitree_go2': dict(kind='procedural_go2', radius_cm=32., half_height_cm=32.,
                           geometry='robot_visuals/go2/standing_visual.npz',
                           manifest='robot_visuals/go2/visual_manifest.json'),
        'unitree_g1': dict(kind='packaged_g1', radius_cm=25., half_height_cm=70., asset=G1_ASSET)})
    if go2_compact_capsule:
        from rac_harness._runtime.unrealzoo.robot_geometry import GO2_COMPACT_CAPSULE
        config['robots']['unitree_go2'].update(
            {key: GO2_COMPACT_CAPSULE[key] for key in ('radius_cm','half_height_cm')})
    if wheel_assets is not None:
        from rac_harness._runtime.unrealzoo.embodiment import WHEELED_BODIES
        for body, kind in WHEELED_BODIES.items():
            src = Path(wheel_assets)/kind
            folder = package/'robot_visuals'/kind
            folder.mkdir(exist_ok=True)
            model = json.loads((src/'model.json').read_text())
            centers = {}
            with np.load(src/'geometry.npz',allow_pickle=False) as mesh:
                for key, pivot in model['pivots_cm'].items():
                    vertices = np.concatenate([mesh['vertices_'+str(s['index'])] for s in model['sections'] if s['group']==key])
                    centers[key] = [pivot[0], pivot[1]+float(vertices[:,1].max()+vertices[:,1].min())/2]
            model['rolling_centers_cm'] = centers
            (folder/'model.json').write_text(json.dumps(model,indent=2)+'\n')
            for name in ('geometry.npz','LICENSE'):
                shutil.copyfile(src/name,folder/name)
            for name in ('model.json','geometry.npz','LICENSE'):
                files[str((folder/name).relative_to(package))] = hashlib.sha256((folder/name).read_bytes()).hexdigest()
            config['robots'][body] = dict(kind=kind,manifest=f'robot_visuals/{kind}/model.json',
                                          geometry=f'robot_visuals/{kind}/geometry.npz')
    (package/'configs').mkdir(exist_ok=True)
    (package/'configs/robot_visuals.json').write_text(json.dumps(config, indent=2)+'\n')
    return config


def load_visual_profile(package, robot_type, *, load_skin=True):
    root = Path(package).resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    declared = manifest.get('robot_visuals')
    if not declared:
        return None
    def inside(name):
        path = (root/name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root):
            raise ValueError('robot visual path escapes package')
        return path
    path = inside(declared)
    config = json.loads(path.read_text())
    if config['version'] != VERSION:
        raise ValueError('unsupported robot visual version')
    for name, digest in config['files'].items():
        if not load_skin and name != config['robots'].get(robot_type, {}).get('manifest'):
            continue
        if hashlib.sha256(inside(name).read_bytes()).hexdigest() != digest:
            raise ValueError('robot visual asset checksum mismatch: '+name)
    if robot_type not in config['robots']:
        return None
    spec = dict(config['robots'][robot_type])
    if spec['kind'] in ('procedural_go2', 'go2w', 'dingo_o'):
        for field in ('geometry', 'manifest'):
            if spec[field] not in config['files']:
                raise ValueError('undeclared robot visual asset')
            spec[field] = str(inside(spec[field]))
    elif spec['kind'] != 'packaged_g1' or spec['asset'] != G1_ASSET:
        raise ValueError('unsupported robot visual asset')
    return dict(spec, version=VERSION, robot_type=robot_type,
                config_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


class VisualRig:
    def __init__(self, client):
        self.client = client

    def request(self, command):
        reply = self.client.request(command, timeout=90)
        if reply is None or (isinstance(reply, str) and reply.lower().startswith('error')):
            raise RuntimeError('robot visual command failed: '+command[:180]+': '+str(reply))
        return reply

    def call(self, target, function, **kwargs):
        result = json.loads(self.request(f'vreflect {target} CALL_JSON {function} '+json.dumps(kwargs,separators=(',', ':'))))
        return result

    def prop(self, target, field):
        return json.loads(self.request(f'vreflect {target} get {field}'))['value']

    def owned(self, component, actor):
        if self.call(component['name'], 'GetOwner')['ReturnValue']['name'] != actor:
            raise RuntimeError('robot visual component resolves to another actor')
        return component['name']

    def component(self, actor, kind, created):
        pose = dict(X=0,Y=0,Z=0,Pitch=0,Yaw=0,Roll=0,ScaleX=1,ScaleY=1,ScaleZ=1)
        component = self.call(actor,'AddComponentByClass',Class='/Script/'+kind,
                              bManualAttachment=False,RelativeTransform=pose,bDeferredFinish=False)['ReturnValue']
        name = self.owned(component, actor)
        created.append(component)
        self.call(name,'SetCollisionEnabled',NewType='NoCollision')
        return component


def vector(values):
    return dict(zip('XYZ', map(float, values)))


def _place(rig, component, position, rotation, scale):
    name = component['name']
    rig.call(name,'K2_SetRelativeLocation',NewLocation=vector(position),bSweep=False,bTeleport=True)
    rig.call(name,'K2_SetRelativeRotation',NewRotation=dict(zip(('Pitch','Yaw','Roll'),rotation)),bSweep=False,bTeleport=True)
    rig.call(name,'SetRelativeScale3D',NewScale3D=vector(scale))


def add_mesh_section(rig, actor, created, points, triangles, point_normals, color, basic):
    """Upload one material section in chunks supported by the 3.1.1 reflection bridge."""
    for start in range(0,len(triangles),500):
        faces = triangles[start:start+500][:,::-1]
        used,inverse = np.unique(faces,return_inverse=True); faces = inverse.reshape(-1,3)
        vertices,normals = points[used],point_normals[used]
        component = rig.component(actor,'ProceduralMeshComponent.ProceduralMeshComponent',created)
        name = component['name']
        def text(v): return '(X=%.5f,Y=%.5f,Z=%.5f)'%tuple(v)
        buffer = ','.join('(Position='+text(v)+',Normal='+text(n)+')' for v,n in zip(vertices,normals))
        low,high = vertices.min(0),vertices.max(0); extent = (high-low)/2
        # shortcut: 3.1.1 loses const-reference arrays in CALL_JSON; use reflected sections until cooked assets are available.
        payload='((ProcVertexBuffer=('+buffer+'),ProcIndexBuffer=('+','.join(map(str,faces.reshape(-1)))+'),SectionLocalBox=(Min='+text(low)+',Max='+text(high)+',IsValid=1),bEnableCollision=False,bSectionVisible=True))'
        actual=json.loads(rig.request('vreflect '+name+' set ProcMeshSections '+payload))['value'][0]
        if len(actual['ProcVertexBuffer'])!=len(vertices) or len(actual['ProcIndexBuffer'])!=faces.size:
            raise RuntimeError('procedural robot geometry was truncated')
        bounds='(Origin='+text((low+high)/2)+',BoxExtent='+text(extent)+',SphereRadius=%.5f)'%np.linalg.norm(extent)
        rig.request('vreflect '+name+' set LocalBounds '+bounds)
        material=rig.call(name,'CreateDynamicMaterialInstance',ElementIndex=0,SourceMaterial=basic,OptionalName='Unitree_'+name)['ReturnValue']
        if not material: raise RuntimeError('robot visual material missing')
        rig.call(material['name'],'SetVectorParameterValue',ParameterName='Color',Value=dict(zip(('R','G','B','A'),color)))
        yield component


def copy_g1_materials(rig, source, target):
    """Recreate template-owned dynamic materials on the visible G1 component."""
    for slot in range(rig.call(source,'GetNumMaterials')['ReturnValue']):
        material = rig.call(source,'GetMaterial',ElementIndex=slot)['ReturnValue']
        if not material:
            continue
        if material['class'] != 'MaterialInstanceDynamic':
            rig.call(target,'SetMaterial',ElementIndex=slot,Material=material['path'])
            continue
        parent = rig.prop(material['name'],'Parent')
        instance = rig.call(target,'CreateDynamicMaterialInstance',ElementIndex=slot,
                            SourceMaterial=parent['path'],OptionalName=f'G1_{target}_{slot}')['ReturnValue']
        if not instance:
            raise RuntimeError('G1 material instance was not created')
        rig.call(instance['name'],'K2_CopyMaterialInstanceParameters',
                 Source=material['path'],bQuickParametersOnly=False)


def install_robot_visual(sim, profile):
    """Add visible components without changing motion, capsule, actor scale or camera."""
    rig, actor = VisualRig(sim.api.client), sim.robot_name
    if str(rig.request('vget /action/game/is_paused')).strip().lower() != 'true':
        raise RuntimeError('robot visual setup requires a paused world')
    measured_scale = rig.call(actor,'GetActorScale3D')['ReturnValue']
    scale = np.array([measured_scale[key] for key in 'XYZ'],float)
    if scale.shape != (3,) or min(scale)<=0 or np.ptp(scale)>1e-5:
        raise RuntimeError('robot visual requires uniform positive actor scale')
    from rac_harness._runtime.unrealzoo.robot_geometry import character_component_targets
    def call(target, function, args=None):
        return rig.call(target, function, **(args or {}))
    component_call, cap, skin = character_component_targets(
        sim, call, rig.prop(actor, 'CapsuleComponent'), rig.prop(actor, 'Mesh'))
    radius = float(component_call(cap,'GetScaledCapsuleRadius')['ReturnValue'])
    half = float(component_call(cap,'GetScaledCapsuleHalfHeight')['ReturnValue'])
    if not np.allclose([radius,half],[profile['radius_cm'],profile['half_height_cm']],atol=.01,rtol=0):
        raise RuntimeError('robot visual must use the calibrated 1.0 capsule')
    before = rig.call(actor,'K2_GetActorLocation')['ReturnValue']
    visible = rig.prop(actor,'Mesh.bVisible')
    created, template = [], None
    started = time.monotonic()
    try:
        if profile['kind'] == 'packaged_g1':
            template = rig.request(f"vset /objects/spawn_from_path_wo_annotation {profile['asset']} 0 0 -10000").strip()
            rig.call(template,'SetActorTickEnabled',bEnabled=False)
            rig.call(template,'SetActorEnableCollision',bNewActorEnableCollision=False)
            origin = rig.call(template,'K2_GetActorLocation')['ReturnValue']
            source = rig.call(template,'K2_GetComponentsByClass',ComponentClass='/Script/Engine.StaticMeshComponent')['ReturnValue']
            parts = []
            for item in source:
                name = rig.owned(item,template); mesh = rig.prop(name,'StaticMesh')
                if not mesh: continue
                pose = rig.call(name,'K2_GetComponentToWorld')['ReturnValue']
                bounds = rig.call('class:KismetSystemLibrary','GetComponentBounds',Component=item['path'])
                parts.append((item, mesh, pose, float(bounds['Origin']['Z'])-float(bounds['BoxExtent']['Z'])-origin['Z']))
            if len(parts)<20: raise RuntimeError('packaged G1 visual components are incomplete')
            floor = min(p[3] for p in parts)
            for item, mesh, pose, _ in parts:
                component = rig.component(actor,'Engine.StaticMeshComponent',created)
                rig.call(component['name'],'SetStaticMesh',NewMesh=mesh['path'])
                position = np.array([pose[k]-origin[k] for k in 'XYZ']); position[2] -= floor+half
                _place(rig,component,position/scale,[pose[k] for k in ('Pitch','Yaw','Roll')],
                       np.array([pose['Scale'+k] for k in 'XYZ'])/scale)
                copy_g1_materials(rig,item['name'],component['name'])
        else:
            _install_go2_mesh(rig, actor, profile, scale, half, created)
        component_call(skin, 'SetVisibility', dict(bNewVisibility=False, bPropagateToChildren=False))
        if rig.call(actor,'K2_GetActorLocation')['ReturnValue']!=before:
            raise RuntimeError('visual installation moved the navigation actor')
        boxes=[]
        for component in created:
            name=rig.owned(component,actor)
            if rig.prop(name,'BodyInstance.CollisionEnabled')!='NoCollision':
                raise RuntimeError('added robot visual has collision enabled')
            box=rig.call('class:KismetSystemLibrary','GetComponentBounds',Component=component['path'])
            center=np.array([box['Origin'][k] for k in 'XYZ']); extent=np.array([box['BoxExtent'][k] for k in 'XYZ'])
            boxes.append((center-extent,center+extent))
        bounds=[np.min([p[0] for p in boxes],axis=0).tolist(),np.max([p[1] for p in boxes],axis=0).tolist()]
        if not np.allclose([component_call(cap,'GetScaledCapsuleRadius')['ReturnValue'],
                            component_call(cap,'GetScaledCapsuleHalfHeight')['ReturnValue']],[radius,half],atol=.01,rtol=0):
            raise RuntimeError('visual installation changed the physical capsule')
        return dict(version=VERSION,robot_type=profile['robot_type'],config_sha256=profile['config_sha256'],
                    components=created,component_count=len(created),radius_cm=radius,half_height_cm=half,
                    actor_scale=scale.tolist(),visual_world_bounds_cm=bounds,loading_wall_s=time.monotonic()-started,
                    articulated_animation=False,changes_motion=False,visual_collision='NoCollision')
    except BaseException:
        for component in reversed(created):
            rig.call(rig.owned(component,actor),'K2_DestroyComponent')
        component_call(skin, 'SetVisibility', dict(bNewVisibility=visible, bPropagateToChildren=False))
        raise
    finally:
        if template: rig.call(template,'K2_DestroyActor')



def _install_go2_mesh(rig, actor, profile, scale, half, created):
    manifest = json.loads(Path(profile['manifest']).read_text())
    basic = '/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial'
    rig.call('class:KismetSystemLibrary', 'LoadAsset_Blocking', Asset=basic)
    with np.load(profile['geometry'], allow_pickle=False) as arrays:
        for section in manifest['sections']:
            index = section['index']
            for component in add_mesh_section(rig, actor, created, arrays[f'vertices_{index}'],
                                              arrays[f'faces_{index}'], arrays[f'normals_{index}'],
                                              section['color'], basic):
                _place(rig, component, [0, 0, -half/scale[2]], [0, 0, 0], 1/scale)


def install_go2_box_skin(sim, profile, drive):
    rig, actor = drive.rig, sim.robot_name
    created = []
    try:
        _install_go2_mesh(rig, actor, profile, drive.root_scale, drive.center_height-.5, created)
        for component in created:
            if rig.prop(rig.owned(component, actor), 'BodyInstance.CollisionEnabled') != 'NoCollision':
                raise RuntimeError('Go2 display mesh has collision enabled')
    except BaseException:
        for component in reversed(created):
            rig.call(rig.owned(component, actor), 'K2_DestroyComponent')
        raise
    return dict(version=VERSION, robot_type=profile['robot_type'], config_sha256=profile['config_sha256'],
                component_count=len(created), components=created, visual_collision='NoCollision',
                articulated_animation=False, changes_motion=False)
