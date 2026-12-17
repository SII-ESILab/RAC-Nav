"""A view of executed odometry only; no scene geometry or evaluator goal lookup."""
import math
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont


def odometry_browser():
    browser = (os.environ.get('SOCIALNAV_ODOMETRY_BROWSER') or shutil.which('google-chrome')
               or shutil.which('chromium'))
    if not browser or not shutil.which(browser):
        raise RuntimeError('MLLM odometry rendering requires Chromium (SOCIALNAV_ODOMETRY_BROWSER)')
    return browser


class OdometryTrace:
    def __init__(self):
        self.origin = None
        self.rows = []

    def relative(self, xyz_cm):
        if self.origin is None or len(xyz_cm) < 3 or not all(math.isfinite(x) for x in xyz_cm[:3]):
            raise ValueError('odometry needs its origin and finite XYZ')
        dx, dy, dz = [(float(x)-y)/100. for x, y in zip(xyz_cm[:3], self.origin[:3])]
        angle = math.radians(self.origin[4])
        return [dx*math.cos(angle)+dy*math.sin(angle), dx*math.sin(angle)-dy*math.cos(angle), dz]

    def append(self, pose_cm, sim_time_s, public_step):
        if (len(pose_cm) != 6 or not all(math.isfinite(x) for x in pose_cm) or
                not math.isfinite(sim_time_s) or sim_time_s < 0 or type(public_step) is not int or public_step < 0):
            raise ValueError('odometry requires finite measured pose, time and execution step')
        if self.origin is None:
            self.origin = list(pose_cm)
        row = dict(public_step=public_step, sim_time_s=float(sim_time_s),
            forward_left_up_m=self.relative(pose_cm), heading_right_deg=float(pose_cm[4]-self.origin[4]))
        if self.rows:
            last = self.rows[-1]
            if public_step == last['public_step'] and row == last:
                return
            if public_step <= last['public_step'] or sim_time_s < last['sim_time_s']:
                raise ValueError('odometry must be appended in execution order')
        self.rows.append(row)

    def snapshot(self, *, goal_cm=None, local_goal_cm=None):
        if not self.rows:
            raise ValueError('odometry is empty')
        result = dict(schema='agent_executed_odometry_v1', source='ideal_odometry',
            frame='origin=start; up=initial forward; left=initial left; metres',
            rows=list(self.rows))
        if goal_cm is not None:
            result['pointgoal_forward_left_up_m'] = self.relative(goal_cm)
        if local_goal_cm is not None:
            result['local_goal_forward_left_up_m'] = self.relative(local_goal_cm)
        return result

    def render(self, *, goal_cm=None, local_goal_cm=None):
        data = self.snapshot(goal_cm=goal_cm, local_goal_cm=local_goal_cm)
        points = [r['forward_left_up_m'] for r in self.rows]
        targets = [(key, data[key]) for key in ('pointgoal_forward_left_up_m', 'local_goal_forward_left_up_m') if key in data]
        image = Image.new('RGB', (1024, 1024), 'white')
        draw = ImageDraw.Draw(image)
        def font(size, bold=False):
            try:
                return ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', size)
            except OSError:
                return ImageFont.load_default(size=size)

        title, label, small = font(32, True), font(24, True), font(22)
        ink, muted, blue, red, gold, green = '#172e48', '#52677b', '#2862ba', '#cf3e3e', '#a56310', '#13765b'
        draw.text((40, 26), 'Executed path', fill=ink, font=title)
        draw.text((40, 75), 'Odometry only  /  initial forward stays up', fill=muted, font=small)

        def marker(kind, x, y, angle=0.):
            if kind == 'Robot':
                a = math.radians(angle)
                forward, right = (math.sin(a), -math.cos(a)), (math.cos(a), math.sin(a))
                draw.ellipse((x-24, y-24, x+24, y+24), fill='white')
                triangle = [(x+forward[0]*f+right[0]*r, y+forward[1]*f+right[1]*r)
                            for f, r in ((23, 0), (-13, 13), (-7, 0), (-13, -13))]
                draw.polygon(triangle, fill=red)
            elif kind == 'Start':
                draw.ellipse((x-10, y-10, x+10, y+10), fill='white', outline=blue, width=4)
            elif kind == 'Local goal':
                draw.polygon([(x,y-12),(x+12,y),(x,y+12),(x-12,y)], fill=gold)
            else:
                draw.line((x-7,y+14,x-7,y-14), fill=green, width=4)
                draw.polygon([(x-5,y-14),(x+15,y-7),(x-5,y)], fill=green)

        kinds = ['Start', 'Robot']+[('PointGoal' if k.startswith('pointgoal') else 'Local goal') for k, _ in targets]
        for i, kind in enumerate(kinds):
            x = 58+i*242
            marker(kind, x, 137)
            draw.text((x+28, 121), kind, fill=ink, font=small)

        # Fit all disclosed positions, rather than reserving an equal area behind the start.
        all_points = points+[p for _, p in targets]
        xs, ys = [-p[1] for p in all_points], [p[0] for p in all_points]
        cx, cy = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
        left, top, right, bottom = 100, 218, 976, 820
        scale = min((right-left)/max(6., (max(xs)-min(xs))*1.35),
                    (bottom-top)/max(6., (max(ys)-min(ys))*1.35))

        def pixel(p):
            return ((left+right)/2+(-p[1]-cx)*scale, (top+bottom)/2-(p[0]-cy)*scale)

        def number(value):
            return f'{0. if abs(value) < 1e-9 else value:g}'

        raw_spacing = (right-left)/scale/6
        magnitude = 10**math.floor(math.log10(raw_spacing))
        spacing = next(v*magnitude for v in (1,2,5,10) if v*magnitude >= raw_spacing)
        draw.rounded_rectangle((left,top,right,bottom), radius=14, fill='#f8fafc', outline='#d8e1ed', width=2)
        for axis in (0,1):
            low, high = ((cx-(right-left)/scale/2,cx+(right-left)/scale/2) if axis == 0
                        else (cy-(bottom-top)/scale/2,cy+(bottom-top)/scale/2))
            for n in range(math.ceil(low/spacing),math.floor(high/spacing)+1):
                value = n*spacing
                if axis == 0:
                    x = pixel([cy,-value])[0]
                    draw.line((x,top+2,x,bottom-2), fill='#d7e1ee' if n == 0 else '#e8edf4', width=2)
                    draw.text((x,bottom+12),number(value),fill=muted,font=small,anchor='mt')
                else:
                    y = pixel([value,-cx])[1]
                    draw.line((left+2,y,right-2,y), fill='#d7e1ee' if n == 0 else '#e8edf4', width=2)
                    draw.text((left-16,y),number(value),fill=muted,font=small,anchor='rm')
        draw.text((left,180),'Forward (m)',fill=muted,font=small)
        draw.text(((left+right)/2,863),'Left  ←  start-relative metres  →  Right',fill=muted,font=small,anchor='mt')
        locations = [pixel(p) for p in points]
        low, high = min(p[2] for p in points), max(p[2] for p in points)
        if len(locations) > 1:
            draw.line(locations, fill=blue, width=7)
            if high-low > 1.:
                for i in range(1,len(points)):
                    fraction = (points[i][2]-low)/(high-low)
                    draw.line(locations[i-1:i+1],fill=(round(40+90*fraction),round(98-40*fraction),186),width=7)
        entries = [('Start', locations[0], blue)]+[
            ('PointGoal' if k.startswith('pointgoal') else 'Local goal',pixel(p),green if k.startswith('pointgoal') else gold)
            for k,p in targets]+[('Robot',locations[-1],red)]
        reserved = [(x-27,y-27,x+27,y+27) for _,(x,y),_ in entries]

        def overlap(a,b):
            return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))

        for kind, (x,y), colour in entries:
            w = draw.textlength(kind,font=label)+20
            candidates = []
            for dx,dy in ((30,-45),(30,16),(-w-30,-45),(-w-30,16),(-w/2,-70),(-w/2,38)):
                bx,by = max(left+8,min(right-w-8,x+dx)),max(top+8,min(bottom-42,y+dy))
                box = (bx,by,bx+w,by+38)
                candidates.append((sum(overlap(box,r) for r in reserved),box))
            box = min(candidates,key=lambda item:item[0])[1]
            reserved.append(box)
            draw.line((x,y,(box[0]+box[2])/2,(box[1]+box[3])/2),fill=colour,width=2)
            draw.rounded_rectangle(box,radius=6,fill='white',outline=colour,width=2)
            draw.text((box[0]+10,box[1]+3),kind,fill=colour,font=label)
        for kind,(x,y),_ in entries:
            marker(kind,x,y,self.rows[-1]['heading_right_deg'])

        # All markers can coincide at reset/arrival; keep each target identifiable without moving it.
        rx,ry = locations[-1]
        for kind,(x,y),colour in entries[:-1]:
            if math.hypot(x-rx,y-ry) < 24:
                draw.ellipse((x-29,y-29,x+29,y+29),outline=colour,width=3)
        bar_m = spacing
        bx,by = right-bar_m*scale,top-25
        draw.line((bx,by,right,by),fill=ink,width=3)
        for x in (bx,right):
            draw.line((x,by-6,x,by+6),fill=ink,width=3)
        draw.text(((bx+right)/2,by-12),f'{number(bar_m)} m',fill=ink,font=small,anchor='mb')
        draw.line((40,911,984,911),fill='#d8e1ed',width=2)
        row = self.rows[-1]
        draw.text((40,928),f"Step {row['public_step']}   ·   {row['sim_time_s']:.1f} s",fill=ink,font=small)
        draw.text((984,928),f'Height {points[-1][2]:+.2f} m',fill=ink,font=small,anchor='rt')
        note = (f'Height: {low:+.1f} to {high:+.1f} m  /  blue low → purple high'
                if high-low > 1. else 'No scene geometry or unobserved free space is shown.')
        draw.text((40,970),note,fill=muted,font=small)
        return image, data

    def render_html(self, *, goal_cm=None, local_goal_cm=None):
        """Export the browser preview from the same permitted input as the PNG renderer."""
        data = self.snapshot(goal_cm=goal_cm, local_goal_cm=local_goal_cm)
        template = Path(__file__).with_name('agent_odometry_view.html').read_text(encoding='utf-8')
        payload = json.dumps(data, allow_nan=False).replace('<', '\\u003c')
        return template.replace('__ODOMETRY_DATA__', payload), data

    def save_observation(self, path, *, goal_cm=None, local_goal_cm=None):
        """Rasterize the reviewed HTML itself so the model sees the same layout."""
        html, data = self.render_html(goal_cm=goal_cm, local_goal_cm=local_goal_cm)
        with tempfile.TemporaryDirectory(prefix='nav_odometry_') as directory:
            temp = Path(directory)
            page = temp/'map.html'
            page.write_text(html, encoding='utf-8')
            capture = temp/'map.png'
            command = [odometry_browser(), '--headless', '--disable-gpu', '--no-first-run',
                       '--disable-background-networking', '--disable-dev-shm-usage', '--hide-scrollbars',
                       '--force-device-scale-factor=1', '--window-size=1024,768',
                       f'--user-data-dir={temp/"profile"}', '--dump-dom', f'--screenshot={capture}', page.as_uri()]
            env = dict(os.environ, XDG_CONFIG_HOME=str(temp/'config'), XDG_CACHE_HOME=str(temp/'cache'))
            result = subprocess.run(command, env=env, capture_output=True, timeout=20, check=True)
            if b'aria-label="Executed robot odometry" data-ready="true"' not in result.stdout:
                raise RuntimeError('odometry page did not finish drawing')
            with Image.open(capture) as shot:
                rgb = shot.convert('RGB')
                bounds = ImageChops.difference(rgb, Image.new('RGB', rgb.size, 'white')).getbbox()
                if not bounds or bounds[3] >= rgb.height:
                    raise RuntimeError('odometry screenshot empty or truncated')
                rgb.crop((0, 0, rgb.width, min(rgb.height, bounds[3]+18))).save(path)
        return data
