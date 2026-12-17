"""Shared normal-speed benchmark RGB/map presentations from recorded inputs."""
from __future__ import annotations

import bisect
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def band_vertices(xyz, width):
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2 or not np.isfinite(xyz).all() or not np.isfinite(width) or width <= 0:
        raise ValueError('Finite spatial path and positive footprint width required')
    d = np.gradient(xyz[:, :2], axis=0)
    norm = np.linalg.norm(d, axis=1)
    normal = np.zeros_like(d)
    valid = norm > 1e-8
    normal[valid] = np.column_stack((-d[valid, 1], d[valid, 0])) / norm[valid, None]
    for i in range(len(normal)):
        if not valid[i]:
            nearest = np.flatnonzero(valid)
            normal[i] = normal[nearest[np.argmin(abs(nearest-i))]] if len(nearest) else [0., 1.]
    offset = np.column_stack((normal * (width/2), np.zeros(len(normal))))
    return xyz+offset, xyz-offset

def band_opacities(xyz, alpha=.30):
    """Decrease opacity with arc distance, capped by the common maximum."""
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2 or not np.isfinite(xyz).all() or not 0 <= alpha <= .30:
        raise ValueError('Invalid path or band opacity')
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1))]
    fraction = (arc[:-1]+arc[1:])/(2*arc[-1]) if arc[-1] > 1e-8 else np.zeros(len(arc)-1)
    return alpha * (1. - .8*fraction)

def candidate_colours(scores, count):
    """Only actual per-candidate Critic scores permit score-based colours."""
    if scores is None:
        return [(190, 190, 190)] * count, False
    try:
        scores = np.asarray(scores, dtype=float)
    except (TypeError, ValueError):
        raise ValueError('Invalid Critic scores') from None
    if scores.shape != (count,) or not np.isfinite(scores).all():
        raise ValueError('Critic scores must match candidates and be finite')
    low, high = float(scores.min()), float(scores.max())
    ratio = (scores-low)/(high-low) if high > low else np.full(count, .5)
    # OpenCV uses BGR: low score blue, high score yellow. The caller applies
    # a separate low-opacity blend so candidates remain in the background.
    return [(int(235-175*v), int(125+105*v), int(55+190*v)) for v in ratio], True
from rac_harness.dashboard_renderer import (
    FFmpegRawVideoWriter, load_json, load_jsonl, load_frame_refs,
    project_world_points_to_third_camera, reconstruct_first_camera_pose,
    xnavdp_local_world_points, write_json,
)

# Palette kept close to the training dashboard's green/amber accents so the
# presentation video reads as part of the same product, not a raw CV dump.
CYAN = (111, 133, 37)      # finetuned-run accent, matches dashboard --green
ORANGE = (45, 118, 173)    # baseline-run accent, matches dashboard --amber
PEOPLE = (196, 92, 196)    # pedestrian violet, kept distinct from both run accents
REFERENCE = (181, 169, 156)  # muted slate for the static reference route
RED = (57, 58, 217)        # contact alert
INK = (38, 36, 32)         # near-black halo/outline used to keep markers legible on any background
HIGHLIGHT = (247, 247, 245)
FONTS = {size: ImageFont.load_default(size=size) for size in (20,22,24,26,28,32)}


def footprint_ring(pose, radius, ground, sides=20):
    """World-space polygon approximating the robot's circular footprint."""
    angles = np.linspace(0, 2*np.pi, sides, endpoint=False)
    return np.column_stack((pose[0]+radius*np.cos(angles), pose[1]+radius*np.sin(angles),
                             np.full(sides, ground)))


def filled_world_polygon(image, world_points, camera, fov, colour, *, rim=(255,255,255)):
    """Sticker-style marker: flat fill, dark rim, thin highlight edge."""
    pixels, valid = project(world_points, camera, image.shape, fov)
    if not valid.all():
        return False
    pts = np.clip(np.rint(pixels), -10000, 10000).astype(np.int32)
    cv2.fillConvexPoly(image, pts, colour, cv2.LINE_AA)
    cv2.polylines(image, [pts], True, INK, 3, cv2.LINE_AA)
    if rim is not None:
        cv2.polylines(image, [pts], True, rim, 1, cv2.LINE_AA)
    return True


def pin_marker(image, point, colour, letter):
    """Rounded start/goal pin: filled disc, dark rim, centred letter."""
    cv2.circle(image, point, 11, INK, -1, cv2.LINE_AA)
    cv2.circle(image, point, 9, colour, -1, cv2.LINE_AA)
    cv2.circle(image, point, 9, (255, 255, 255), 1, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, .55, 2)
    origin = (point[0]-tw//2, point[1]+th//2)
    cv2.putText(image, letter, origin, cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 2, cv2.LINE_AA)


def fading_stroke(image, points, camera, fov, colour, width=2):
    """Fade both the path and its outline toward the last point."""
    pixels, valid = project(points, camera, image.shape, fov)
    total = max(len(pixels)-1, 1)
    halo = np.zeros(image.shape[:2], np.uint8)
    fill = np.zeros_like(halo)
    for i in reversed(range(len(pixels)-1)):
        a, b = pixels[i:i+2]
        if not valid[i:i+2].all():
            continue
        p, q = [tuple(np.clip(np.rint(v), -100000, 100000).astype(int)) for v in (a, b)]
        ok, p, q = cv2.clipLine((0, 0, image.shape[1], image.shape[0]), p, q)
        if not ok:
            continue
        opacity = round(255*(1-.85*i/total))
        cv2.line(halo, p, q, opacity, width+2, cv2.LINE_AA)
        cv2.line(fill, p, q, opacity, width, cv2.LINE_AA)
    for mask, tint in ((halo, INK), (fill, colour)):
        alpha = mask[:, :, None]/255.
        image[:] = np.rint(image*(1-alpha)+np.asarray(tint)*alpha).astype(np.uint8)


def timed_frames(refs, rows, dt):
    """Use simulation time, including gaps; wall time includes paused inference."""
    by_step = {int(r['step']): r for r in rows}
    frames = []
    for ref in refs:
        row = by_step.get(ref.index)
        if row is None:
            raise ValueError(f'RGB frame {ref.index} has no recorded pose')
        stamp = float(row.get('sim_time_s', (ref.index + 1) * dt))
        if not math.isfinite(stamp) or (frames and stamp <= frames[-1][0]):
            raise ValueError('RGB simulation times must be finite and increasing')
        frames.append((stamp, ref.path, row))
    if not frames:
        raise ValueError('No original RGB frames retained; compressed dashboards cannot replace them')
    return frames


def recorded_predictions(traces):
    for row in traces:
        if row.get('event') == 'prediction_installed':
            yield row
            continue
        plan = row.get('trajectory_plan') or {}
        if not plan.get('xy_m') or row.get('robot_pose_cm') is None:
            continue
        xy = np.asarray(plan['xy_m'], float)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2:
            continue
        # Public steps start at one. Display only the selected ground projection.
        yield dict(installed_step=int(row['public_step']) - 1,
                   trajectory_anchor_robot_pose_cm=row['robot_pose_cm'],
                   selected_trajectory_forward_left_up_m=np.column_stack((xy, np.zeros(len(xy)))))


def selected_world(prediction, ground_z):
    """Never substitute an MPC rollout or a hash for the selected model path."""
    if prediction is None or 'selected_trajectory_forward_left_up_m' not in prediction:
        return np.empty((0, 3))
    path = np.asarray(prediction['selected_trajectory_forward_left_up_m'], float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError('Invalid recorded selected model path')
    if np.max(np.abs(path[:, :2])) <= 1e-8:
        return np.empty((0, 3))
    world = xnavdp_local_world_points({}, path, anchor_pose_cm=prediction[
        'trajectory_anchor_robot_pose_cm'], ground_z_cm=ground_z)
    return world[1:] if np.array_equal(world[0], world[1]) else world


def project(points, camera, shape, fov):
    return project_world_points_to_third_camera(np.asarray(points, float).reshape(-1, 3),
        camera, shape[:2], horizontal_fov_deg=fov)


def stroke(image, points, camera, fov, colour, width=2, dashed=False, round_joins=False):
    pixels, valid = project(points, camera, image.shape, fov)
    segments, joints = [], []
    for i, (a, b) in enumerate(zip(pixels[:-1], pixels[1:])):
        if not valid[i:i+2].all():
            continue
        p, q = [tuple(np.clip(np.rint(v), -100000, 100000).astype(int)) for v in (a, b)]
        ok, p, q = cv2.clipLine((0, 0, image.shape[1], image.shape[0]), p, q)
        if ok:
            if dashed:
                # Space dashes in pixels. NavMesh vertices can be many meters apart.
                vector = np.subtract(q, p)
                length = float(np.linalg.norm(vector))
                for start in range(0, math.ceil(length), 14):
                    pieces = np.array([start, min(start+8, length)])[:, None]
                    segments.append(np.rint(p + pieces * vector / length).astype(np.int32))
            else:
                segments.append(np.asarray([p,q],np.int32))
                joints += [p, q]
    if segments:
        cv2.polylines(image,segments,False,INK,width+2,cv2.LINE_AA)
        if round_joins:
            # Mitered cv2 joins look jagged on a thick trail; round them with dots.
            for v in joints:
                cv2.circle(image,v,width//2+1,INK,-1,cv2.LINE_AA)
        cv2.polylines(image,segments,False,colour,width,cv2.LINE_AA)
        if round_joins:
            for v in joints:
                cv2.circle(image,v,width//2,colour,-1,cv2.LINE_AA)
    return len(segments)


def ground_band(image, world, camera, fov, width, colour):
    if len(world) < 2:
        return
    left, right = band_vertices(world, width)
    opacity = band_opacities(world)
    mask = np.zeros(image.shape[:2], np.float32)
    for i in reversed(range(len(world)-1)):
        quad = np.asarray([left[i], left[i+1], right[i+1], right[i]])
        pixels, valid = project(quad, camera, image.shape, fov)
        if valid.all():
            cv2.fillConvexPoly(mask, np.clip(np.rint(pixels), -10000, 10000).astype(np.int32),
                               float(opacity[i]), cv2.LINE_AA)
    blend = mask[:, :, None]
    image[:] = np.clip(image*(1-blend) + np.asarray(colour)*blend, 0, 255).astype(np.uint8)
    stroke(image, world, camera, fov, colour)


def map_view(background, calibration, metadata, rows, index, prediction, colour, radius, half_height):
    image = background.copy()
    camera = calibration['camera_pose_cm_pitch_yaw_roll_deg']
    fov = float(calibration['horizontal_fov_deg'])
    row = rows[index]
    pose = np.asarray(row.get('physical_robot_pose', row['robot_pose']), float)
    ground = pose[2] - half_height + 2.
    reference = np.asarray(metadata.get('sampled_navmesh_path', []), float)
    # Reference poses use the benchmark navigation origin, not the ground plane.
    nav_height = float((row.get('navigation_pose_calibration') or {}).get(
        'reference_capsule_half_height_cm', half_height))
    if metadata.get('stop_radius_m'):
        goal = np.asarray(metadata['robot_goal'], float)
        ring = footprint_ring(goal, 100 * metadata['stop_radius_m'], goal[2] - nav_height + 2., sides=64)
        stroke(image, np.vstack([ring, ring[0]]), camera, fov, (130, 210, 135), 1)
    if reference.ndim == 2 and len(reference) > 1 and reference.shape[1] >= 3:
        reference = reference[:, :3].copy()
        reference[:, 2] -= nav_height - 2.
        stroke(image, reference, camera, fov, REFERENCE, 2, True)
    trail = np.asarray([r.get('physical_robot_pose', r['robot_pose'])[:3]
                        for r in rows[:index+1]], float)
    trail[:, 2] -= half_height - 2.
    stroke(image, trail, camera, fov, colour, 4, round_joins=True)
    selected = selected_world(prediction, ground)
    if len(selected) >= 2:
        fading_stroke(image, selected, camera, fov, colour, 3)
    stamp = float(row['sim_time_s'])
    show_people = str(metadata.get('difficulty', '')).lower() != 'static'
    people = {}
    for prior in reversed(rows[:index+1] if show_people else []):
        prior_time = float(prior['sim_time_s'])
        if stamp-prior_time > 2.:
            break
        for agent in prior.get('nearby_agents', []):
            if agent.get('type') != 'human' or not agent.get('present', True):
                continue
            p = np.asarray(agent.get('pose', [])[:3], float)
            if p.shape == (3,) and np.isfinite(p).all():
                p[2] = ground  # Display markers on the current local floor plane.
                people.setdefault(agent['id'], []).append((prior_time, p))
    active = {a['id'] for a in row.get('nearby_agents', [])
              if show_people and a.get('type') == 'human' and a.get('present', True)}
    for identity in active:
        track = sorted(people.get(identity, []), key=lambda p: p[0])
        if not track:
            continue
        points = np.asarray([p[1] for p in track])
        if len(points) >= 2:
            fading_stroke(image, points[::-1], camera, fov, PEOPLE, 2)
        pixels, valid = project(points[-1:], camera, image.shape, fov)
        if valid[0]:
            p = tuple(np.clip(np.rint(pixels[0]), -100000, 100000).astype(int))
            if 0 <= p[0] < image.shape[1] and 0 <= p[1] < image.shape[0]:
                # Short velocity hint drawn first and capped in pixel length so it stays a
                # hint, not a dominant arrow; the person glyph is drawn on top of its base.
                elapsed = track[-1][0]-track[0][0]
                if elapsed > .05:
                    end = points[-1]+.8*(points[-1]-points[0])/elapsed
                    q, ok = project([end], camera, image.shape, fov)
                    if ok[0]:
                        vector = np.clip(np.rint(q[0]), -100000, 100000).astype(int) - np.asarray(p)
                        length = float(np.hypot(*vector))
                        if length > 1e-6:
                            vector = (vector * min(length, 22.)/length).astype(int)
                            endpoint = (p[0]+vector[0], p[1]+vector[1])
                            clipped, start, endpoint = cv2.clipLine((0,0,image.shape[1],image.shape[0]),p,endpoint)
                            if clipped:
                                cv2.arrowedLine(image,start,endpoint,INK,3,cv2.LINE_AA,tipLength=.4)
                                cv2.arrowedLine(image,start,endpoint,PEOPLE,2,cv2.LINE_AA,tipLength=.4)
                # Top-down person glyph: a ground shadow, a shoulder disc and a head dot.
                cv2.ellipse(image, (p[0], p[1]+6), (5, 2), 0, 0, 360, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(image, p, 6, INK, -1, cv2.LINE_AA)
                cv2.circle(image, p, 5, PEOPLE, -1, cv2.LINE_AA)
                cv2.circle(image, (p[0], p[1]-6), 3, INK, -1, cv2.LINE_AA)
                cv2.circle(image, (p[0], p[1]-6), 2, PEOPLE, -1, cv2.LINE_AA)
                cv2.circle(image, p, 6, (255,255,255), 1, cv2.LINE_AA)
    yaw = np.deg2rad(pose[4])
    # Robot as a filled disc (true footprint radius) with a chevron pointing at heading,
    # instead of a bare outlined square, so it reads as an agent rather than a bounding box.
    filled_world_polygon(image, footprint_ring(pose, radius, ground), camera, fov, colour)
    nose = pose[:2] + 1.5*radius*np.array([np.cos(yaw), np.sin(yaw)])
    left = pose[:2] + .55*radius*np.array([np.cos(yaw+2.5), np.sin(yaw+2.5)])
    right = pose[:2] + .55*radius*np.array([np.cos(yaw-2.5), np.sin(yaw-2.5)])
    chevron = np.column_stack(([nose,left,right], np.full(3, ground)))
    filled_world_polygon(image, chevron, camera, fov, (255,255,255), rim=None)
    for name, tint in (('robot_start',(176,156,134)), ('robot_goal',(104,176,96))):
        xyz = np.asarray(metadata.get(name, [])[:3], float)
        if xyz.shape == (3,):
            xyz[2] -= nav_height - 2.
            uv, ok = project([xyz],camera,image.shape,fov)
            if ok[0]:
                point = tuple(np.clip(np.rint(uv[0]),-100000,100000).astype(int))
                pin_marker(image, point, tint, 'S' if name == 'robot_start' else 'G')
    contact = row.get('unreal_hit', {})
    if contact.get('valid') and contact.get('hit'):
        uv, ok = project([[pose[0],pose[1],ground]],camera,image.shape,fov)
        if ok[0]:
            point = tuple(np.rint(uv[0]).astype(int))
            cv2.circle(image,point,16,RED,-1,cv2.LINE_AA)
            cv2.circle(image,point,16,(255,255,255),2,cv2.LINE_AA)
            cv2.drawMarker(image,point,(255,255,255),cv2.MARKER_TILTED_CROSS,14,3,cv2.LINE_AA)
    return image, len(active)


def compose(first, overhead, *, label, scene, stamp, end, source_hz, colour,
            prediction_available, background_verified, goal_distance, people, instruction='', stop_radius_m=None, stopped=False):
    """Typeset at final resolution; never enlarge tiny labels from source RGB."""
    paper, line, ink, muted = (243,245,247), (224,230,223), (45,53,59), (100,108,113)
    canvas = np.full((800, 1920, 3), paper, np.uint8)
    pil = Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)); draw = ImageDraw.Draw(pil, 'RGBA')
    def rgb(tint):
        return tuple(reversed(tint))
    panels = (('First-person RGB',24,first),('Global scene + motion',978,overhead))
    for title, x, image in panels:
        draw.rounded_rectangle((x-2,134,x+920,662),radius=14,fill=(255,255,255),outline=line,width=1)
        if image is not None:
            scale = min(910/image.shape[1], 510/image.shape[0])
            size = (round(image.shape[1]*scale),round(image.shape[0]*scale))
            resized = cv2.resize(image,size,interpolation=cv2.INTER_CUBIC)
            px, py = x+4+(910-size[0])//2, 138+(510-size[1])//2
            tile = Image.fromarray(cv2.cvtColor(resized,cv2.COLOR_BGR2RGB))
            pil.paste(tile,(px,py))
    while len(label) > 1 and draw.textlength(label, font=FONTS[32]) > 292:
        label = label[:-2] + '…'
    draw.rounded_rectangle((24,18,42+draw.textlength(label,font=FONTS[32]),60),radius=6,fill=rgb(colour))
    draw.text((33,39),label,font=FONTS[32],fill=(255,255,255),anchor='lm')
    draw.text((24,66),scene,font=FONTS[22],fill=muted)
    if instruction:
        lines = ['']
        for word in instruction.split():
            candidate = (lines[-1]+' '+word).strip()
            if draw.textlength(candidate, font=FONTS[20]) > 980:
                lines.append(word)
            else:
                lines[-1] = candidate
        if len(lines) > 3:
            lines[2] = lines[2][:-3]+'...'
        draw.multiline_text((350, 14), '\n'.join(lines[:3]), font=FONTS[20], fill=ink, spacing=5)
    draw.text((1370,24),f'{stamp:05.1f} / {end:05.1f} s  |  1x',font=FONTS[28],fill=ink)
    draw.text((24,106),'First-person RGB',font=FONTS[26],fill=ink)
    draw.text((978,106),'Global scene + motion',font=FONTS[26],fill=ink)
    legend=[('Reference route',REFERENCE,'dash'),('Executed trail',colour,'line')]
    if prediction_available:
        legend.append(('Current prediction',colour,'fade'))
    if people is not None:
        legend.append(('People',PEOPLE,'person'))
    legend += [('Robot',colour,'robot'),('Contact',RED,'contact')]
    for i,(title,tint,kind) in enumerate(legend):
        x,y=24+i*(1878//len(legend)),679
        if kind=='dash':
            for j in (0,16):
                draw.line((x+j,y+9,x+j+10,y+9),fill=rgb(tint),width=3)
        elif kind=='line':
            draw.line((x,y+9,x+28,y+9),fill=rgb(tint),width=5,joint='curve')
        elif kind=='fade':
            for j in range(5):
                draw.line((x+j*6,y+9,x+j*6+5,y+9),fill=rgb(tint)+(255-j*35,),width=5)
        elif kind=='person':
            draw.ellipse((x+7,y+4,x+23,y+18),fill=rgb(tint),outline=ink,width=2)
            draw.ellipse((x+11,y-3,x+19,y+5),fill=rgb(tint),outline=ink,width=2)
        elif kind=='robot':
            draw.ellipse((x+5,y,x+25,y+20),fill=rgb(tint),outline=ink,width=2)
            draw.polygon(((x+15,y+2),(x+10,y+14),(x+20,y+14)),fill=(255,255,255))
        else:
            draw.ellipse((x+5,y-1,x+27,y+21),fill=rgb(tint))
            draw.line((x+11,y+4,x+21,y+15),fill=(255,255,255),width=3)
            draw.line((x+11,y+15,x+21,y+4),fill=(255,255,255),width=3)
        draw.text((x+38,y-6),title,font=FONTS[20],fill=ink)
    note = (f'RGB source {source_hz:g} Hz | original frames held between captures'
            if source_hz < 9.9 else f'RGB source {source_hz:g} Hz')
    draw.text((24,727),note,font=FONTS[20],fill=muted)
    draw.text((24,759),('Executed motion only' if not prediction_available
         else 'Current selected path on the ground plane'),font=FONTS[20],fill=muted)
    status = f'Goal {goal_distance:.2f} m' if goal_distance is not None else 'Goal distance unavailable'
    if stop_radius_m:
        status += f'  |  STOP radius {stop_radius_m:g} m  |  ' + ('STOP issued' if stopped else 'Awaiting STOP')
    if people is not None:
        status += f'  |  People {people}'
    draw.text((978,727),status,font=FONTS[22],fill=ink)
    draw.text((978,759),('Background camera readback verified | local ground-plane projection'
         if background_verified else 'Legacy background: camera readback unavailable'),font=FONTS[20],fill=muted)
    return cv2.cvtColor(np.asarray(pil.convert('RGB')),cv2.COLOR_RGB2BGR)


def render_navdp_presentation(episode_dir, row, output_video, output_keyframe, work_dir, **_):
    """Match the public renderer entry point; preserve all simulation time."""
    episode_dir, output_video, output_keyframe = map(Path,(episode_dir,output_video,output_keyframe))
    if output_video.exists() or output_keyframe.exists():
        raise FileExistsError('Presentation outputs must not replace an existing run')
    metadata = load_json(episode_dir/'metadata.json')
    metadata.setdefault('difficulty', row.get('difficulty', ''))
    show_people = str(metadata['difficulty']).lower() != 'static'
    rows = load_jsonl(episode_dir/'logs/step_data.jsonl')
    if not rows:
        raise ValueError('Missing recorded poses')
    dt = float((metadata.get('dynamic_runtime') or {}).get('control_dt_s',.1))
    for r in rows:
        r.setdefault('sim_time_s',(int(r['step'])+1)*dt)
    times = [float(r['sim_time_s']) for r in rows]
    if not np.isfinite(times).all() or any(b <= a for a,b in zip(times,times[1:])):
        raise ValueError('Pose simulation times must increase')
    frames = timed_frames(load_frame_refs(episode_dir/'frames/synchronized/first_rgb'),rows,dt)
    frame_times = [p[0] for p in frames]
    source_hz = 1/float(np.median(np.diff(frame_times))) if len(frames)>1 else 1/dt
    traces = load_jsonl(episode_dir/'logs/adapter_trace.jsonl')
    predictions = sorted(recorded_predictions(traces),
                         key=lambda p:int(p['installed_step']))
    installs = [int(p['installed_step']) for p in predictions]
    top_path = episode_dir/'visualization/unreal_topdown.png'
    top_meta_path = top_path.with_suffix('.json')
    background = cv2.imread(str(top_path))
    if background is None:
        raise ValueError('Missing original static scene texture')
    # Enhance dark overhead captures for display only. RGB observations are unchanged.
    dark = np.percentile(cv2.cvtColor(background, cv2.COLOR_BGR2GRAY), 85) < 65
    if dark:
        background = cv2.LUT(background, np.round(205*(np.arange(256)/255)**.62).astype(np.uint8))
    else:
        background = cv2.convertScaleAbs(background, alpha=.82)
    task_file = episode_dir/'vln_task.json'
    task = load_json(task_file) if task_file.exists() else {}
    instruction = task.get('instruction', '')
    if task.get('stop_anchor_m'):
        from .vln_arrival import radius as stop_radius
        metadata['robot_goal'] = [100 * value for value in task['stop_anchor_m']]
        metadata['stop_radius_m'] = stop_radius(task)
        if task.get('reference_path_m'):
            metadata['sampled_navmesh_path'] = 100 * np.asarray(task['reference_path_m'], float)
    stop_steps = [r['public_step'] for r in load_jsonl(episode_dir/'logs/events.jsonl')
                  if r.get('event') == 'policy_stop' and r.get('public_step') is not None]
    calibration = load_json(top_meta_path)
    physical = (metadata.get('proxy_camera') or {}).get('runtime_calibration',{})
    geometry = (physical.get('proxy_geometry') or {}).get('collision_geometry',{})
    half_height, radius = float(geometry.get('half_height_cm',32.)),float(geometry.get('radius_cm',32.))
    label = row.get('presentation_label') or row.get('method') or metadata.get('method') or 'Navigation'
    colour = ORANGE if row.get('presentation_variant')=='baseline' else CYAN
    fps = 10.
    start, end = frame_times[0], times[-1]
    count = int(round((end-start)*fps))+1
    if count <= 0:
        raise ValueError('Empty simulation interval')
    output_video.parent.mkdir(parents=True,exist_ok=True)
    output_keyframe.parent.mkdir(parents=True,exist_ok=True)
    writer = FFmpegRawVideoWriter(shutil.which('ffmpeg') or 'ffmpeg',output_video,
        Path(work_dir)/'logs/ffmpeg.log',width=1920,height=800,fps=fps)
    cached_index = -1
    selected_frames, keyframe, best_distance = [], None, float('inf')
    available = False
    try:
        for i in range(count):
            stamp = min(end,start+i/fps)
            index = max(0,bisect.bisect_right(times,stamp+.0001)-1)
            current = rows[index]
            source_index = max(0,bisect.bisect_right(frame_times,stamp+.0001)-1)
            if source_index != cached_index:
                cached_index = source_index
                rgb = cv2.imread(str(frames[source_index][1]))
                if rgb is None:
                    raise ValueError('Missing original RGB image')
                source_row = frames[source_index][2]
                pidx = bisect.bisect_right(installs,int(source_row['step']))-1
                pred = predictions[pidx] if pidx>=0 else None
                has_geometry = pred is not None and 'selected_trajectory_forward_left_up_m' in pred
                available |= has_geometry
                if has_geometry:
                    pose = source_row.get('physical_robot_pose',source_row['robot_pose'])
                    camera,_ = reconstruct_first_camera_pose(metadata,pose)
                    fov = float(metadata['proxy_camera']['horizontal_fov_deg'])
                    candidates = pred.get('candidate_trajectories_forward_left_up_m',[])
                    colours,_ = candidate_colours(pred.get('critic_values'),len(candidates))
                    faint = rgb.copy()
                    for candidate,tint in zip(candidates,colours):
                        points = xnavdp_local_world_points({},candidate,anchor_pose_cm=pred[
                            'trajectory_anchor_robot_pose_cm'],ground_z_cm=float(pose[2])-half_height+2.)
                        stroke(faint,points,camera,fov,tint,1)
                    rgb = cv2.addWeighted(faint,.14,rgb,.86,0)
                    world = selected_world(pred,float(pose[2])-half_height+2.)
                    ground_band(rgb,world,camera,fov,2*radius,colour)
            pidx = bisect.bisect_right(installs,int(current['step']))-1
            pred = predictions[pidx] if pidx>=0 else None
            overhead,people = map_view(background,calibration,metadata,rows,index,pred,colour,radius,half_height)
            goal_cm = current.get('goal_distance')
            if (goal_cm is None or metadata.get('stop_radius_m')) and metadata.get('robot_goal'):
                goal_cm = math.dist(current['robot_pose'][:2], metadata['robot_goal'][:2])
            canvas = compose(rgb,overhead,label=label,scene=metadata.get('map_id',''),stamp=stamp,end=end,
                source_hz=round(source_hz,2),colour=colour,prediction_available=has_geometry,
                background_verified=calibration.get('camera_pose_readback_verified') is True,
                goal_distance=float(goal_cm)/100. if goal_cm is not None else None,
                people=people if show_people else None, instruction=instruction,
                stop_radius_m=metadata.get('stop_radius_m'),
                stopped=bool(stop_steps and current['step']+1 >= stop_steps[0]))
            writer.write(canvas)
            selected_frames.append(int(current['step']))
            distance = float(current.get('nearest_human_distance') or float('inf'))
            if not show_people:
                distance = abs(stamp-(start+end)/2)
            if keyframe is None or distance < best_distance:
                keyframe, best_distance = canvas, distance
        writer.close()
    except Exception:
        writer.abort()
        raise
    if not cv2.imwrite(str(output_keyframe),keyframe):
        raise OSError('Failed to write presentation keyframe')
    result = dict(dashboard_version='rgb_global_motion_v2',render_backend='opencv_rawvideo_ffmpeg_pipe',
        dashboard_layout='first_person_rgb_beside_global_scene_motion',
        dashboard_panels=['first_person_rgb_with_recorded_prediction',
            'static_scene_with_route_trail_prediction'+('_people' if show_people else '')],
        fps=fps,source_rgb_fps=source_hz,playback_speed=1.,simulation_start_s=start,
        simulation_end_s=end,video_duration_s=count/fps,rendered_frame_count=count,
        selected_steps=selected_frames,prediction_geometry_available=available,
        background_camera_readback_verified=calibration.get('camera_pose_readback_verified') is True,
        people_overlay_enabled=show_people,
        overhead_gamma=.62 if dark else 1.,
        prediction_source='recorded selection or installed trajectory plan' if available else None,
        source_episode=str(episode_dir),presentation_only=True)
    write_json(output_video.with_suffix('.json'),result)
    return result
