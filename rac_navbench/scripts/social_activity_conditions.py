"""Native prop rigs for bounded social-animation experiments.

Rig approval belongs to the catalogue, not to successful UnrealCV commands.
This helper does not modify the frozen episode protocol.
"""
import json
import time
from pathlib import Path

from PIL import Image


class ActivityConditions:
    def __init__(self, client):
        self.client = client
        self.owned = []
        self.commands = []

    def request(self, command, *, timeout=20):
        if getattr(self.client, '_native_transport_failed', False):
            raise ConnectionError('Native transport failed; refusing further requests')
        try:
            result = self.client.request(command, timeout=timeout)
        except (TimeoutError, ConnectionError, OSError):
            # A timed-out FIFO reply can arrive during the next request.
            self.client._native_transport_failed = True
            raise
        self.commands.append({'command': command, 'response': result})
        if result is None:
            self.client._native_transport_failed = True
            raise ConnectionError(f'{command}: no native response')
        if str(result).lower().startswith('error'):
            raise RuntimeError(f'{command}: {result}')
        return result

    def call(self, actor, function, **arguments):
        result = self.request(f'vreflect {actor} CALL_JSON {function} ' +
                              json.dumps(arguments, separators=(',', ':')))
        value = json.loads(result)
        if value.get('ReturnValue') is False:
            raise RuntimeError(f'{actor}.{function} returned false')
        return value

    def spawn(self, asset, name, xyz):
        result = self.request(f'vset /objects/spawn_from_path_wo_annotation {asset} {name} ' +
                              ' '.join(map(str, xyz)), timeout=180)
        if str(result).strip() != name:
            raise RuntimeError(f'Unexpected spawned actor: {result}')
        self.owned.append(name)
        return name

    def attach(self, actor, name, asset, socket, location, rotation, scale=1.):
        self.spawn(asset, name, (0, 0, -1000))
        self.call(name, 'SetActorEnableCollision', bNewActorEnableCollision=False)
        mesh = json.loads(self.request(f'vreflect {actor} get Mesh'))['value']['path']
        self.call(name, 'K2_AttachToComponent', Parent=mesh, SocketName=socket,
                  LocationRule='SnapToTarget', RotationRule='SnapToTarget',
                  ScaleRule='KeepWorld', bWeldSimulatedBodies=False)
        self.transform(name, location, rotation, scale)

    def transform(self, name, location, rotation, scale=1.):
        # Use transform functions; raw reflected field writes need not dirty render state.
        self.call(name, 'K2_SetActorRelativeLocation',
                  NewRelativeLocation=dict(zip(('X', 'Y', 'Z'), location)),
                  bSweep=False, bTeleport=True)
        self.call(name, 'K2_SetActorRelativeRotation',
                  NewRelativeRotation=dict(zip(('Pitch', 'Yaw', 'Roll'), rotation)),
                  bSweep=False, bTeleport=True)
        components = scale if isinstance(scale, (list, tuple)) else [scale]*3
        self.call(name, 'SetActorScale3D', NewScale3D=dict(zip(('X', 'Y', 'Z'), components)))

    def place_on_support(self, name, parent):
        """Place an object's actual lower bound on the support's actual upper bound."""
        args=dict(bOnlyCollidingComponents=False,bIncludeFromChildActors=False)
        support=self.call(parent,'GetActorBounds',**args)
        child=self.call(name,'GetActorBounds',**args)
        xyz=list(map(float,self.request(f'vget /object/{name}/location').split()))
        if len(xyz)!=3:raise RuntimeError('Supported object has no valid position')
        xyz[2]+=support['Origin']['Z']+support['BoxExtent']['Z']-child['Origin']['Z']+child['BoxExtent']['Z']
        self.call(name,'K2_SetActorLocation',NewLocation=dict(zip(('X','Y','Z'),xyz)),bSweep=False,bTeleport=True)
        return xyz

    def capture(self, path):
        path = Path(path)
        self.request(f'vget /camera/0/lit {path}')
        deadline = time.monotonic() + 5
        while True:
            try:
                with Image.open(path) as frame:
                    return frame.convert('RGB')
            except (OSError, ValueError):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'Image was not written: {path}')
                time.sleep(.05)

    def stop(self, actor, props):
        self.request(f'vbp {actor} stop_social_anim_montage')
        for name in props:
            self.call(name, 'SetActorHiddenInGame', bNewHidden=True)

    def play_animation(self, actor, animation, *, sequence_asset=None):
        """Use the native montage, or an explicitly requested same-name sequence."""
        if sequence_asset is not None and not (
                sequence_asset.startswith('/Game/') and
                sequence_asset.endswith(f'/AS_{animation}.AS_{animation}')):
            raise ValueError('Sequence playback must use the requested animation, without substitution')
        self.request(f'vbp {actor} set_social_anim {animation}')
        if sequence_asset is None:
            return dict(method='set_social_anim', montage_name='AM_'+animation)
        instance = json.loads(self.request(f'vreflect {actor} get Mesh.AnimScriptInstance'))['value']
        if not isinstance(instance, dict) or f'.{actor}.' not in instance.get('path', ''):
            raise RuntimeError('Animation instance does not belong to the requested actor')
        owner = self.call(instance['name'], 'GetOwningActor').get('ReturnValue')
        if not isinstance(owner, dict) or owner.get('name') != actor:
            raise RuntimeError('Reflected animation instance resolved to a different actor')
        loaded = self.call('class:KismetSystemLibrary', 'LoadAsset_Blocking',
                           Asset=sequence_asset).get('ReturnValue')
        if not isinstance(loaded, dict) or loaded.get('path') != sequence_asset or loaded.get('class') != 'AnimSequence':
            raise RuntimeError('Requested animation sequence did not load')
        montage = self.call(instance['name'], 'PlaySlotAnimationAsDynamicMontage',
            Asset=sequence_asset, SlotNodeName='DefaultSlot', BlendInTime=.25,
            BlendOutTime=.25, InPlayRate=1., LoopCount=1,
            BlendOutTriggerTime=-1., InTimeToStartMontageAt=0.).get('ReturnValue')
        if not isinstance(montage, dict) or not montage.get('name'):
            raise RuntimeError('Sequence did not create a dynamic montage')
        return dict(method='dynamic_montage_from_sequence', sequence_asset=sequence_asset,
                    montage_name=montage['name'], montage_path=montage['path'])

    def cleanup(self):
        for name in reversed(self.owned):
            self.call(name, 'K2_DestroyActor')
        self.owned.clear()
