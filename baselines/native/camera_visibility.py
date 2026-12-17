"""Visibility policy for the controlled Go2, separate from optical calibration."""
import json


EGO_EXCLUDED = 'rgb_depth_ego_excluded_v1'
LEGACY_RGB_ONLY = 'rgb_ego_excluded_v1'


class DepthSelfVisibility:
    """Toggle exactly one actor in owned Depth scene-capture lists."""
    def __init__(self, client, robot_name, depth_actors):
        self.client=client
        root=self.read(f'vreflect {robot_name} get RootComponent')['path']
        self.robot=root.rsplit('.',1)[0]
        if not self.robot.endswith('.'+robot_name):
            raise RuntimeError('Controlled actor identity is ambiguous')
        self.others={}
        for actor in depth_actors:
            field=f'{actor} {{op}} FusionCamSensor.DepthCamSensor.HiddenActors'
            self.others[actor]=(field,[item['path'] for item in self.read(
                'vreflect '+field.format(op='get')) if item['path']!=self.robot])
        self.excluded_actors=set()

    def read(self, command):
        return json.loads(self.client.request(command,timeout=20))['value']

    def set(self, excluded):
        for actor,(field,others) in self.others.items():
            paths=[*others,self.robot] if excluded else others
            measured=self.read('vreflect '+field.format(op='set')+' ('+','.join(map(json.dumps,paths))+')')
            if {item['path'] for item in measured}!=set(paths):
                raise RuntimeError('Private depth camera HiddenActors readback did not match')
            if excluded:
                self.excluded_actors.add(actor)
            else:
                self.excluded_actors.discard(actor)
