"""Read and validate a local RAC-NavBench v1.0 dataset without UnrealZoo."""
from collections import Counter
from hashlib import file_digest, sha256
import argparse
import json
from pathlib import Path

import numpy as np

from rac_harness import metrics
from rac_harness.result_integrity import object_sha256
from rac_navbench.vln.task import check_pair, validate_task
from rac_navbench.vln.rgb_backends import evaluation_rgb_profile
from rac_harness.metric_contract import validate_episode_contract
from rac_harness.occupancy_compliance import SocialOccupancy
from rac_harness.scene_doors import _load_instance_catalog, resolve_door_paths
from rac_harness.robot_visuals import load_visual_profile


LEVELS = {'static': 'Static', 'moderate': 'Moderate', 'high': 'High'}


class Dataset:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.manifest = self.json('manifest.json')
        if self.manifest.get('schema') != 'rac_navbench_1_0' or self.manifest['metric_contract_version'] != metrics.VERSION:
            raise ValueError('Expected a RAC-NavBench v1.0 manifest')

    def inside(self, path):
        local = Path(path)
        if local.is_absolute() or '..' in local.parts:
            raise ValueError(f'Expected a dataset-relative path: {path}')
        actual = (self.root / local).resolve(strict=True)
        if not actual.is_relative_to(self.root):
            raise ValueError(f'Path escapes dataset: {path}')
        return actual

    def json(self, path):
        return json.loads(self.inside(path).read_text(encoding='utf-8'))

    def jsonl(self, path):
        with self.inside(path).open(encoding='utf-8') as file:
            for line in file:
                if line.strip():
                    yield json.loads(line)

    def routes(self, subset=None):
        path = self.manifest['task_index']
        if subset is not None:
            path = self.manifest['subsets'][subset]
        return self.json(path)['routes']

    def tasks(self, subset=None):
        for route in self.routes(subset):
            for level, interfaces in route['levels'].items():
                for task_type, path in interfaces.items():
                    yield route, LEVELS[level], task_type, self.json(path)

    def verify_assets(self):
        inventory = self.json(self.manifest['asset_checksums'])['files']
        declared = set()
        for item in inventory:
            path = self.inside(item['path'])
            if path in declared or path.stat().st_size != item['bytes']:
                raise ValueError(f'Invalid inventory entry: {item["path"]}')
            declared.add(path)
            with path.open('rb') as handle:
                if file_digest(handle,'sha256').hexdigest() != item['sha256']:
                    raise ValueError(f'Asset checksum mismatch: {item["path"]}')
        if not inventory:
            raise ValueError('Empty dataset inventory')
        return len(inventory)

    def validate(self, *, checksums=True):
        m = self.manifest
        dev = m['evaluation_scope']=='development'
        assets = self.verify_assets() if checksums else None
        expected_levels = {'Static':6} if dev else {'Static':269,'Moderate':269,'High':269}
        reference_routes = self.routes()
        keys = {(r['map_id'],r['route_id']) for r in reference_routes}
        maps = {r['map_id'] for r in reference_routes}
        if len(reference_routes) != len(keys) or len(keys)!=(6 if dev else 269) or len(maps)!=(1 if dev else 32):
            raise ValueError('Unexpected scene or route inventory')
        episodes = {}
        for episode_file in sorted(self.inside(m['episodes']).glob('*.jsonl')):
            with episode_file.open('rb') as stream:
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    episode = json.loads(line)
                    key = episode['episode_id']
                    if key in episodes:
                        raise ValueError(f'Duplicate environment: {key}')
                    validate_episode_contract(episode)
                    episodes[key] = (episode['map_id'], episode_file.relative_to(self.root).as_posix(),
                        offset, len(line), sha256(line).hexdigest(),object_sha256(episode))
        bindings = {key: set() for key in episodes}
        level_counts = Counter()
        vln_pairs = {}
        for route, level, task_type, task in self.tasks():
            ref = task['source_episode_id']
            expected = episodes.get(ref)
            actual = (route['map_id'], *[task[k] for k in ('episode_file','byte_offset','byte_length','line_sha256','episode_sha256')])
            if actual != expected:
                raise ValueError(f'Task is not bound to the matching frozen episode: {ref}')
            if task_type in bindings[ref] or task['source_route_family_id'] != route['route_family_id']:
                raise ValueError(f'Duplicate task or incorrect route family: {ref}')
            bindings[ref].add(task_type)
            if task_type == 'vln':
                validate_task(task)
                vln_pairs.setdefault((route['map_id'],route['route_id']),[]).append(task)
            level_counts[level,task_type] += 1
        if any(types != {'vln', 'pointgoal'} for types in bindings.values()):
            raise ValueError('Each episode needs a PointGoal and VLN task')
        if not dev:
            for tasks in vln_pairs.values():
                check_pair(tasks)
        if len(episodes) != sum(expected_levels.values()):
            raise ValueError('Environment inventory does not match the split')
        if level_counts != Counter({(l,t):n for l,n in expected_levels.items() for t in ('pointgoal','vln')}):
            raise ValueError(f'Unexpected task counts: {level_counts}')
        if not dev:
            full = {(r['map_id'],r['route_id']) for r in self.routes('Full-269')}
            paired = {(r['map_id'],r['route_id']) for r in self.routes('Paired-32')}
            if full != keys or not paired <= full or len(paired) != 32 or {a for a,b in paired} != maps:
                raise ValueError('Invalid Full-269 or Paired-32 membership')
        if m.get('instructions'):
            instructions = list(self.jsonl(m['instructions']))
            texts = {row['route_family_id']: row['instruction'] for row in instructions}
            if any(texts.get(task['source_route_family_id']) != task['instruction']
                   for tasks in vln_pairs.values() for task in tasks):
                raise ValueError('Instruction and VLN task disagree')
            if len(texts) != len(keys) or len(instructions) != len(keys):
                raise ValueError(f'Unexpected instruction count: {len(instructions)}')
        else:
            instructions = []
        for map_id in maps:
            with np.load(self.inside(Path(m['navmesh'])/map_id/'surface.npz'),allow_pickle=False) as nav:
                points = nav['actor_xyz_cm']
                if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all() or not len(points):
                    raise ValueError(f'Invalid NavMesh for {map_id}')
            SocialOccupancy(self.inside(Path(m['social_occupancy'])/map_id))
        if m.get('scene_door_config'):
            instances, policy = resolve_door_paths(self.root)
            if not maps <= set(_load_instance_catalog(instances,policy)['maps']):
                raise ValueError('Door catalog lacks a scene')
        if m.get('rgb_configuration'):
            for map_id in maps:
                evaluation_rgb_profile(self.root, map_id)
        if m.get('robot_visuals'):
            for body in m['supported_robot_types']:
                load_visual_profile(self.root,body)
        result = dict(scenes=len(maps), routes=len(keys), environments=len(episodes),
                      tasks=sum(level_counts.values()), instructions=len(instructions), hashed_files=assets)
        if not dev:
            result['dev_city'] = Dataset(self.root/'dev_city').validate(checksums=False)
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['validate'])
    parser.add_argument('dataset',type=Path)
    args=parser.parse_args()
    print(json.dumps(Dataset(args.dataset).validate(),indent=2))


if __name__=='__main__':
    main()
