"""Observed RGB-D people for SocialNav-Map; never accepts simulator actor state."""
import json
import math
from pathlib import Path
import numpy as np
from .camera_profiles import camera_rotation


WEIGHTS_FILE = 'maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth'


def weights_path(root):
    return Path(root) / 'pointgoal/SocialNav-Map/.weights' / WEIGHTS_FILE


def project_person(mask, depth_m, intrinsic, mount, odometry_pose):
    """Estimate the visible foot location from segmented, calibrated depth."""
    mask = np.asarray(mask, dtype=bool)
    depth = np.asarray(depth_m)
    if mask.shape != depth.shape or mask.ndim != 2:
        raise ValueError('Person mask and native depth must have matching image geometry')
    rows, columns = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if len(rows) < 12:
        return None
    foot = rows >= np.quantile(rows, .9)
    rows, columns = rows[foot], columns[foot]
    z = float(np.median(depth[rows, columns]))
    v, u = float(np.median(rows)), float(np.median(columns))
    k = np.asarray(intrinsic, dtype=float)
    optical = np.array([(u-k[0,2])*z/k[0,0], (v-k[1,2])*z/k[1,1], z])
    rotation = camera_rotation(mount['yaw_left_deg'], mount['pitch_up_deg'], mount.get('roll_clockwise_deg', 0.))
    body = np.asarray(mount['position_m']) + rotation @ optical
    pose = np.asarray(odometry_pose)
    c, s = math.cos(pose[3]), math.sin(pose[3])
    position = np.array([pose[0]+c*body[0]-s*body[1],
                         pose[1]+s*body[0]+c*body[1], pose[2]+body[2]])
    # Floor membership is estimated from visible feet, with depth uncertainty.
    if abs(position[2]-pose[2]) > .75:
        return None
    return dict(position_odom_m=position.tolist(), foot_pixel_uv=[u,v], depth_m=z)


class PersonTracks:
    """Associate only visible detections; absent people are not emitted as observations."""
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def update(self, points, timestamp):
        self.tracks = {key:value for key,value in self.tracks.items() if timestamp-value['time'] <= 1.5}
        available = set(self.tracks)
        visible = {}
        for point in sorted(points, key=lambda p:tuple(p['position_odom_m'])):
            position = np.asarray(point['position_odom_m'])
            candidates = []
            for key in available:
                previous = self.tracks[key]
                elapsed = timestamp-previous['time']
                distance = np.linalg.norm(position[:2]-previous['position'][:2])
                if 0 < elapsed and distance <= .6+2.*elapsed:
                    candidates.append((float(distance),key))
            velocity = np.zeros(2)
            observed_heading = False
            if candidates:
                _, key = min(candidates)
                available.remove(key)
                previous = self.tracks[key]
                velocity = (position[:2]-previous['position'][:2])/(timestamp-previous['time'])
                observed_heading = bool(np.linalg.norm(velocity) >= .2)
            else:
                key = self.next_id
                self.next_id += 1
            self.tracks[key] = dict(position=position, time=timestamp)
            visible[key] = dict(point, velocity_odom_mps=velocity.tolist(),
                                orientation_observed=observed_heading)
        return visible


class RGBDPeople:
    def __init__(self, checkpoint, device, profile, threshold=.9, evidence=None):
        import torch
        from torchvision.models.detection import maskrcnn_resnet50_fpn
        if not Path(checkpoint).is_file():
            raise FileNotFoundError('Missing declared RGB-D people detector weights: '+str(checkpoint))
        self.detector = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        self.detector.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        self.detector = self.detector.to(device).eval()
        self.device = device
        self.threshold = threshold
        self.mount = profile['views'][0]['pose']
        self.evidence = Path(evidence) if evidence else None
        self.reset()

    def reset(self):
        self.tracker = PersonTracks()
        self.visible = {}
        self.origin = None
        self.last_detections = 0

    def update(self, rgb, depth_m, intrinsic, odometry_pose, timestamp):
        import torch
        if self.origin is None:
            self.origin = np.array(odometry_pose, dtype=float, copy=True)
        image = torch.from_numpy(np.ascontiguousarray(np.asarray(rgb).transpose(2,0,1))).to(self.device).float()/255.
        with torch.inference_mode():
            prediction = self.detector([image])[0]
        keep = (prediction['labels'] == 1) & (prediction['scores'] >= self.threshold)
        masks = (prediction['masks'][keep,0] >= .5).cpu().numpy()
        scores = prediction['scores'][keep].cpu().numpy()
        points = []
        for mask, score in zip(masks, scores):
            point = project_person(mask, depth_m, intrinsic, self.mount, odometry_pose)
            if point is not None:
                points.append(dict(point, score=float(score)))
        self.last_detections = len(masks)
        self.visible = self.tracker.update(points, float(timestamp))
        if self.evidence:
            with self.evidence.open('a') as stream:
                stream.write(json.dumps(dict(sim_time_s=float(timestamp), input_source='native_RGB_and_depth_only',
                    detector='torchvision MaskRCNN ResNet50 FPN COCO_V1', threshold=self.threshold,
                    detection_count=len(masks), visible_tracks=self.visible))+'\n')

    def agent_states(self):
        """Bridge the released predictor's format using perceived positions and motion."""
        states = {}
        for key, track in self.visible.items():
            x,y,z = track['position_odom_m']
            vx,vy = track['velocity_odom_mps']
            # The released orientation predictor uses (row,col)=(-sin(a),-cos(a)).
            angle = math.atan2(vy,vx)-self.origin[3]+math.pi
            states[key] = dict(position=[-y,-x], full_position=np.array([-y,z,-x]),
                orientation=angle, orientation_observed=track['orientation_observed'],
                source='RGB-D_estimate')
        return states
