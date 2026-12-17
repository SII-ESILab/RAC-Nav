"""Thin observation/output bindings around released inference code.

Each class runs inside that method's environment. No episode, route, map or
scoring labels are accepted by this module.
"""
from __future__ import annotations

import argparse
import ast
import copy
import itertools
import time
from typing import Any,Dict
from collections import OrderedDict
from collections import deque
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import random
import re

import cv2
import numpy as np
import torch

ROOT = Path(os.environ.get('RAC_MODELS', Path.home()/"rac-models"))
REGISTRY = json.loads(Path(os.environ.get('SOCIALNAV_MODEL_REGISTRY', Path(__file__).resolve().parents[1]/'registry.json')).read_text())


def numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


@contextmanager
def dinov2_main(*, pretrained=None):
    """Use the existing main-branch hub cache without probing GitHub's branch.

    Each backend has its own native process. Restrict the temporary binding to
    model construction and restore it even when loading the release fails.
    """
    original = torch.hub.load
    def build(repo, model, *args, **kwargs):
        if repo == 'facebookresearch/dinov2':
            repo = 'facebookresearch/dinov2:main'
            if pretrained is not None:
                kwargs['pretrained'] = pretrained
        return original(repo, model, *args, **kwargs)
    torch.hub.load = build
    try:
        yield
    finally:
        torch.hub.load = original


def spatial(points, *, xyz=False, xyyaw=False, raw=None):
    points = numpy(points)
    if points.ndim != 2 or points.shape[1] < 2 or not np.isfinite(points).all():
        raise ValueError('Native trajectory must be finite Nx2 or Nx3')
    if xyz and xyyaw or (xyyaw and points.shape[1]!=3):
        raise ValueError('native XY/yaw and XYZ are distinct trajectory definitions')
    return dict(kind='trajectory', xy_m=points[:, :2],
                z_m=points[:, 2] if xyz and points.shape[1] == 3 else None,
                path_yaw_rad=points[:,2] if xyyaw else None,
                raw=raw or {})


class Backend:
    def needs_observation(self):
        return True

    def __init__(self, key):
        self.key = key
        self.info = REGISTRY[key]
        self.project = ROOT/self.info['project']
        self.checkpoint = ROOT/self.info['weights'] if self.info.get('weights') else None
        self.device = 'cuda:0'
        path=os.environ.get('SOCIALNAV_NATIVE_CAMERA_PROFILE')
        self.camera_profile=json.loads(Path(path).read_text()) if path else None
        self.camera_intrinsic=np.array([[320.,0.,320.],[0.,320.,180.],[0.,0.,1.]])
        self.camera_parameters={}
        if self.camera_profile:
            from baselines.native.camera_profiles import observation_spec
            self.camera_intrinsic=np.asarray(observation_spec(self.camera_profile)['intrinsic'])
            self.camera_parameters=self.camera_profile.get('backend_parameters',{})

    def reset(self, request):
        seed = int(request['seed'])
        random.seed(seed);np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.spec = request.get('observation_spec', {})

    def observe(self, arrays, request):
        pass


def released_nodes(path,names,namespace,*,transform=None):
    """Execute released inference classes without importing a simulator evaluator.

    Nodes remain unmodified unless an explicit owned transform is supplied.
    Simulator initialization, datasets, metrics and top-down visualization
    imports are deliberately not executed.
    """
    tree=ast.parse(Path(path).read_text())
    selected=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    if {n.name for n in selected}!=set(names):raise ValueError('Missing released inference definition')
    namespace=dict(namespace,__name__='released_native_inference',Agent=object)
    module=ast.Module(body=selected,type_ignores=[])
    if transform is not None:module=transform(module)
    exec(compile(ast.fix_missing_locations(module),str(path),'exec'),namespace)
    return namespace


def record_generation(owner,model,*,output_includes_prompt=True):
    original=model.generate
    def generate(*args,**kwargs):
        output=original(*args,**kwargs)
        ids=output.sequences if hasattr(output,'sequences') else output
        inp=args[0] if args else kwargs.get('input_ids',kwargs.get('inputs'))
        count=int(inp.shape[-1]) if inp is not None else None
        owner.last_usage=dict(input_tokens=count,output_tokens=int(ids.shape[-1])-(count or 0) if output_includes_prompt else int(ids.shape[-1]),
                              source='actual native generation token IDs')
        return output
    model.generate=generate


class NaVid(Backend):
    def __init__(self,key):
        super().__init__(key)
        # Use the released class verbatim; Habitat supplies only its Agent base
        # and optional top-down visualization, neither is needed by inference.
        from navid.constants import IMAGE_TOKEN_INDEX,DEFAULT_IMAGE_TOKEN,DEFAULT_IM_START_TOKEN,DEFAULT_IM_END_TOKEN
        from navid.conversation import conv_templates,SeparatorStyle
        from navid.model.builder import load_pretrained_model
        from navid.mm_utils import tokenizer_image_token,get_model_name_from_path,KeywordsStoppingCriteria
        ns=dict(globals(),**locals())
        from .navid_adapter import normalize_action_text, released_policy_ast
        ns['_socialnav_normalize_action_text']=normalize_action_text
        cls=released_nodes(self.project/'agent_navid.py',['NaVid_Agent'],ns,
                           transform=released_policy_ast)['NaVid_Agent']
        self.model=cls(str(self.checkpoint),tempfile.mkdtemp(prefix='navid-native-',dir='/dev/shm'),require_map=False)
        predict=self.model.predict_inference
        def capture_text(prompt):
            self.last_generation=predict(prompt)
            return self.last_generation
        self.model.predict_inference=capture_text
        record_generation(self,self.model.model)

    def reset(self,request):
        super().reset(request);self.model.reset();self.instruction=request['instruction'];self.last_usage=None;self.last_generation=None

    def act(self,arrays,request):
        from .navid_adapter import REVISION, normalize_action_text
        self.last_generation=None;self.last_usage=None
        result=self.model.act({'rgb':arrays['rgb'],'instruction':{'text':self.instruction}}, {},'benchmark')
        action=result['action']
        return dict(kind='stop' if action==0 else 'discrete',actions=[{0:'stop',1:'forward',2:'left',3:'right'}[action]],
                    distance_m=.25,turn_deg=30.,raw=dict(result,generated_text=self.last_generation,
                        parser_text=normalize_action_text(self.last_generation) if self.last_generation is not None else None,
                        adapter_revision=REVISION),usage=self.last_usage)


class StreamVLN(Backend):
    def __init__(self,key):
        super().__init__(key)
        sys.path.insert(0,str(self.project/'streamvln'))
        from transformers import AutoTokenizer,AutoConfig
        import transformers
        from PIL import Image
        from model.stream_video_vln import StreamVLNForCausalLM
        from utils.utils import dict_to_cuda,DEFAULT_IMAGE_TOKEN,IMAGE_TOKEN_INDEX,DEFAULT_MEMORY_TOKEN,MEMORY_TOKEN_INDEX,DEFAULT_VIDEO_TOKEN
        VLNEvaluator=released_nodes(self.project/'streamvln/streamvln_agent.py',['VLNEvaluator'],dict(globals(),**locals()))['VLNEvaluator']
        config=AutoConfig.from_pretrained(self.checkpoint)
        config.mm_vision_tower=str(ROOT/'_shared/weights/siglip-so400m-patch14-384')
        config.vision_tower=config.mm_vision_tower
        self.model=StreamVLNForCausalLM.from_pretrained(str(self.checkpoint),config=config,
            attn_implementation='sdpa',torch_dtype=torch.bfloat16,low_cpu_mem_usage=True).to(self.device).eval()
        self.model.model.num_history=8;self.model.reset(1);self.model.requires_grad_(False)
        # The official v1_3 bundle contains weights but omits tokenizer files.
        # Load the matching Qwen2 vocabulary explicitly (llava metadata otherwise
        # causes AutoTokenizer to incorrectly select a Llama tokenizer).
        tokenizer=AutoTokenizer.from_pretrained(ROOT/'_shared/weights/streamvln-tokenizer',model_max_length=4096,padding_side='right')
        tokenizer.additional_special_tokens=['<|im_start|>','<|im_end|>']
        camera_matrix=np.eye(4);camera_matrix[:3,:3]=self.camera_intrinsic
        self.agent=VLNEvaluator({'camera_intrinsic':camera_matrix},
            model=self.model,tokenizer=tokenizer,args=argparse.Namespace(num_frames=32,num_future_steps=4,num_history=8))
        record_generation(self,self.model,output_includes_prompt=False)

    def reset(self,request):
        super().reset(request);self.agent.reset_memory();self.instruction=request['instruction'];self.last_usage=None

    def observe(self,arrays,request):
        if request.get('event')=='primitive_completed':
            self.agent.step(0,arrays['rgb'],self.instruction,run_model=False)
            self.agent.step_id+=1

    def act(self,arrays,request):
        actions,seconds,text=self.agent.step(0,arrays['rgb'],self.instruction,run_model=True)
        self.agent.step_id+=1
        # The released parser treats an empty action string as STOP.
        return dict(kind='discrete',actions=[{0:'stop',1:'forward',2:'left',3:'right'}[a] for a in actions],
                    distance_m=.25,turn_deg=15.,raw=dict(text=text,native_latency_s=seconds),usage=self.last_usage)


class NaVILA(Backend):
    def __init__(self,key):
        super().__init__(key)
        # The released builder eagerly imports unrelated InternViT/RADIO towers
        # that require FlashAttention. Keep its actual SigLIP construction code
        # and load only the checkpoint's selected vision implementation.
        import types
        from transformers import AutoConfig,PretrainedConfig,PreTrainedModel
        function=released_nodes(self.project/'llava/model/multimodal_encoder/builder.py',
            ['build_vision_tower'],dict(globals(),**locals()))['build_vision_tower']
        def build_vision_tower(*args,**kwargs):
            from llava.model.multimodal_encoder.siglip_encoder import SiglipVisionTower,SiglipVisionTowerS2
            function.__globals__.update(SiglipVisionTower=SiglipVisionTower,SiglipVisionTowerS2=SiglipVisionTowerS2)
            return function(*args,**kwargs)
        module=types.ModuleType('llava.model.multimodal_encoder.builder');module.build_vision_tower=build_vision_tower
        sys.modules[module.__name__]=module
        from llava.model.builder import load_pretrained_model
        from llava.mm_utils import get_model_name_from_path
        self.tokenizer,self.model,self.processor,_=load_pretrained_model(str(self.checkpoint),get_model_name_from_path(str(self.checkpoint)))

    def reset(self,request):
        super().reset(request);self.history=[];self.instruction=request['instruction']

    def observe(self,arrays,request):
        if request.get('event')=='primitive_completed':
            from PIL import Image
            self.history.append(Image.fromarray(arrays['rgb']))

    def act(self,arrays,request):
        from PIL import Image
        from llava.conversation import conv_templates,SeparatorStyle
        from llava.mm_utils import process_images,tokenizer_image_token,KeywordsStoppingCriteria
        from llava.constants import IMAGE_TOKEN_INDEX
        self.history.append(Image.fromarray(arrays['rgb']))
        frames=list(self.history);count=self.model.config.num_video_frames
        while len(frames)<count:frames.insert(0,Image.new('RGB',(512,512)))
        indices=np.linspace(0,len(frames)-1,num=count-1,endpoint=False,dtype=int)
        frames=[frames[i] for i in indices]+[frames[-1]]
        interleaved='<image>\n'*(len(frames)-1)
        question=(f'Imagine you are a robot programmed for navigation tasks. You have been given a video '
                  f'of historical observations {interleaved}, and current observation <image>\n. Your assigned task is: "{self.instruction}" '
                  'Analyze this series of images to decide your next action, which could be turning left or right by a specific '
                  'degree, moving forward a certain distance, or stop if the task is completed.')
        conv=conv_templates['llama_3'].copy();conv.append_message(conv.roles[0],question);conv.append_message(conv.roles[1],None)
        images=process_images(frames,self.processor,self.model.config).to(self.model.device,dtype=torch.float16)
        ids=tokenizer_image_token(conv.get_prompt(),self.tokenizer,IMAGE_TOKEN_INDEX,return_tensors='pt')[None].cuda()
        stop=conv.sep if conv.sep_style!=SeparatorStyle.TWO else conv.sep2
        with torch.inference_mode():
            out=self.model.generate(ids,images=images,do_sample=False,temperature=0.,max_new_tokens=32,use_cache=True,
                stopping_criteria=[KeywordsStoppingCriteria([stop],self.tokenizer,ids)],pad_token_id=self.tokenizer.eos_token_id)
        text=self.tokenizer.batch_decode(out,skip_special_tokens=True)[0].strip()
        if text.endswith(stop):text=text[:-len(stop)].strip()
        if re.search(r'\bstop\b',text,re.I):actions=['stop']
        else:
            action=next((a for a,p in [('forward','is move forward'),('left','is turn left'),('right','is turn right')] if re.search(p,text,re.I)),None)
            if action is None:raise ValueError('Native NaVILA output has no parseable action: '+text)
            match=re.search(r'(?:move forward|turn left|turn right) (\d+)',text,re.I)
            unit=25 if action=='forward' else 15
            value=int(match.group(1)) if match else unit
            if value%unit:value=min([unit,2*unit,3*unit],key=lambda x:abs(x-value))
            actions=[action]*max(1,value//unit)
        return dict(kind='discrete',actions=actions,distance_m=.25,turn_deg=15.,raw=dict(text=text),
                    usage=dict(output_tokens=int(out.shape[-1]),source='native generation output IDs; visual prompt expansion unavailable'))


class AwareVLN(NaVILA):
    def __init__(self,key):
        super().__init__(key)
        for name,token in [('reason_token_id','<BEGIN_OF_REASONING>'),('act_token_id','<BEGIN_OF_ACTION>')]:
            ident=self.tokenizer.convert_tokens_to_ids(token)
            if ident in (-1,None,self.tokenizer.unk_token_id):raise ValueError('Missing native reasoning/action token: '+token)
            setattr(self.model.config,name,ident)

    def reset(self,request):
        super().reset(request);self.last_reasoning='';self.last_reason_step=0

    def act(self,arrays,request):
        from PIL import Image
        from llava.conversation import conv_templates,SeparatorStyle
        from llava.mm_utils import process_images,tokenizer_image_token,KeywordsStoppingCriteria
        from llava.constants import IMAGE_TOKEN_INDEX
        nodes=released_nodes(self.project/'evaluation/vlnce_baselines/awarevln_trainer.py',
            ['sample_and_pad_images','extract_reasoning'],dict(globals(),Image=Image))
        self.history.append(Image.fromarray(arrays['rgb']))
        frames=nodes['sample_and_pad_images'](self.history,num_frames=self.model.config.num_video_frames)
        interleaved='<image>\n'*(len(frames)-1);texts=[];usage=0
        for _ in range(4):
            question=(f'Imagine you are a robot programmed for navigation tasks. You have been given a video '
                f'of historical observations {interleaved}, and current observation <image>\n. '
                f'Your assigned task is: "{self.instruction}". ')
            if self.last_reasoning:
                question+=f'The reasoning from {len(self.history)-self.last_reason_step} steps ago was: "{self.last_reasoning}". '
            question+=('Analyze this series of images to decide whether to predict the next action or to perform reasoning. '
                'If action prediction, decide your next action, which could be turning left or right by a specific degree, '
                'moving forward a certain distance, or stop if the task is completed. '
                'If reasoning, describe your current observations, assess task progress, and provide a high-level plan for the next steps.')
            conv=conv_templates['llama_3'].copy();conv.append_message(conv.roles[0],question);conv.append_message(conv.roles[1],None)
            ids=tokenizer_image_token(conv.get_prompt(),self.tokenizer,IMAGE_TOKEN_INDEX,return_tensors='pt')[None].cuda()
            images=process_images(frames,self.processor,self.model.config).to(self.model.device,dtype=torch.float16)
            stop=conv.sep if conv.sep_style!=SeparatorStyle.TWO else conv.sep2
            with torch.inference_mode():
                out=self.model.generate(ids,images=images,do_sample=False,temperature=0.,max_new_tokens=256,use_cache=True,
                    stopping_criteria=[KeywordsStoppingCriteria([stop],self.tokenizer,ids)],pad_token_id=self.tokenizer.eos_token_id)
            usage+=int(out.shape[-1]);text=self.tokenizer.batch_decode(out,skip_special_tokens=False)[0].strip()
            for token in [stop,conv.sep2]:
                if token and text.endswith(token):text=text[:-len(token)].strip()
            if text.startswith('<|begin_of_text|>'):text=text[len('<|begin_of_text|>'):].strip()
            texts.append(text)
            if text.startswith('<BEGIN_OF_REASONING>'):
                self.last_reasoning=nodes['extract_reasoning'](text[len('<BEGIN_OF_REASONING>'):]);self.last_reason_step=len(self.history)
                continue
            if text.startswith('<BEGIN_OF_ACTION>'):text=text[len('<BEGIN_OF_ACTION>'):].strip()
            if re.search(r'\bstop\b',text,re.I):actions=['stop']
            else:
                action=next((a for a,p in [('forward','move forward'),('left','turn left'),('right','turn right')] if re.search(p,text,re.I)),'forward')
                unit=25 if action=='forward' else 15
                match=re.search(r'(?:move forward|turn left|turn right) (\d+)',text,re.I)
                number=int(match.group(1)) if match else unit
                if number%unit:number=min([unit,2*unit,3*unit],key=lambda x:abs(x-number))
                actions=[action]*max(1,number//unit)
            return dict(kind='discrete',actions=actions,distance_m=.25,turn_deg=15.,raw=dict(texts=texts),
                        usage=dict(output_tokens=usage,source='actual native generation IDs across reasoning calls'))
        return dict(kind='stop',raw=dict(texts=texts,stop_source='released reasoning-stuck guard after four reasoning outputs'),
                    usage=dict(output_tokens=usage,source='actual native generation IDs'))


class Flux(Backend):
    def __init__(self, key):
        super().__init__(key)
        sys.path.insert(0, str(self.project))
        from .flux_backend import FluxBackend
        self.model = FluxBackend(self.checkpoint, device=self.device)

    def reset(self, request):
        super().reset(request)
        self.model.reset(seed=request['seed'])

    def act(self, arrays, request):
        output = self.model.predict(arrays['rgb'], arrays['depth_m'], arrays['goal_forward_left_m'])
        return spatial(output.trajectory, xyyaw=True, raw=dict(native_xy_yaw=output.trajectory,
            candidates=output.candidates, critic_scores=output.critic_scores,
            selected_index=output.selected_index, critic_fallback=output.critic_fallback))


class NavDP(Backend):
    def __init__(self, key):
        super().__init__(key)
        from policy_agent import NavDP_Agent
        self.agent = NavDP_Agent(self.camera_intrinsic,
            navi_model=str(self.checkpoint), device=self.device)
        state = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        expected = self.agent.navi_former.state_dict()
        self.agent.navi_former.load_state_dict({k:state[k] for k in expected}, strict=True)

    def reset(self, request):
        super().reset(request)
        self.agent.reset(1, -3.)

    def act(self, arrays, request):
        goal = np.array([[*arrays['goal_forward_left_m'], 0.]], np.float32)
        with torch.no_grad():
            selected, candidates, values, _ = self.agent.step_pointgoal(goal, arrays['rgb'][None], arrays['depth_m'][None,...,None])
        return spatial(selected[0], xyz=True, raw=dict(selected_xyz=selected[0], candidates=candidates, critic_scores=values))


class XNavDP(Backend):
    def __init__(self, key):
        super().__init__(key)
        from policy_agent import NavDP_Agent
        self.agent = NavDP_Agent(self.camera_intrinsic,
            navi_model=str(self.checkpoint), embodiment=2, device=self.device)
        state = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        expected = self.agent.navi_former.state_dict()
        self.agent.navi_former.load_state_dict({k:state[k] for k in expected}, strict=True)

    def reset(self, request):
        super().reset(request); self.agent.reset(1)

    def act(self, arrays, request):
        pose = arrays.get('odometry_pose', np.zeros(4))
        quaternion = np.array([[0.,0.,math.sin(pose[3]/2),math.cos(pose[3]/2)]])
        goal = np.array([[*arrays['goal_forward_left_m'], 0.]], np.float32)
        # Native diffusion guidance differentiates its critic internally.
        result = self.agent.step_pointgoal_with_guidance(goal, arrays['rgb'][None], arrays['depth_m'][None,...,None], pose[None,:3], quaternion)
        selected = numpy(result[0])[0]
        return spatial(selected, xyz=True, raw=dict(selected_xyz=selected,
            candidates=numpy(result[1]), critic_scores=numpy(result[2])))


class LiMo(Backend):
    def __init__(self, key):
        super().__init__(key)
        from limo.src.models.components.limo_net import LimoNet
        from safetensors.torch import load_file
        with dinov2_main():
            self.model = LimoNet(pretrained=False)
        self.model.load_state_dict(load_file(str(self.checkpoint)), strict=True)
        self.model.to(self.device).eval()

    def act(self, arrays, request):
        from PIL import Image
        image = self.model.transform(Image.fromarray(arrays['rgb'])).unsqueeze(0).to(self.device)
        # PointGoal supplies no terminal heading. Bind neutral relative yaw=0,
        # explicitly in the method spec; never use a reference-route heading.
        goal = torch.tensor([[*arrays['goal_forward_left_m'], 0.]], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            output = self.model({'image_front':image, 'goal':goal})[0]
        return spatial(output, xyyaw=True, raw=dict(native_xy_yaw=numpy(output), goal_yaw_default_rad=0.))


class FlowPilot(Backend):
    def __init__(self, key):
        super().__init__(key)
        from flowpilot import navigator
        from .onnx_runtime import cpu_session
        # Preserve the released class in its own namespace with an owned session
        # factory. No global monkey patch or second, unbounded session is created.
        cls = released_nodes(navigator.__file__, ['FlowPilotNavigator'],
                             dict(vars(navigator), make_session=cpu_session))['FlowPilotNavigator']
        directory = ROOT/self.info['weights_directory']
        # This deployment explicitly uses the verified CPU ONNX provider.
        self.model = cls(onnx_path=directory/'flowpilot-dst-small/flowpilot_dst_fastvit_t12.onnx', device='cpu')
        self.frames = deque(maxlen=self.model.context_size)
        self.ego = deque(maxlen=self.model.context_size)

    def reset(self, request):
        super().reset(request); self.model.reset(); self.frames.clear(); self.ego.clear(); self.last_time = None

    def observe(self, arrays, request):
        if request['sim_time_s'] == self.last_time:
            return
        self.last_time = request['sim_time_s']
        frame = cv2.resize(arrays['rgb'], (self.model.image_w,self.model.image_h))
        self.frames.append(np.moveaxis(frame.astype(np.float32)/255., -1, 0))
        self.ego.append(np.asarray(arrays.get('measured_ego_vw', [0.,0.]), np.float32))

    def act(self, arrays, request):
        self.observe(arrays, request)
        trajectories, scores = self.model.inference_trajectory(np.asarray(self.frames)[None],
            goal_xy=arrays['goal_forward_left_m'][None], ego_vw=np.asarray(self.ego)[None])
        best = trajectories[0,0]
        return dict(kind='trajectory', xy_m=best[:,:2], times_s=(np.arange(len(best))+1)*self.model.plan_dt,
            yaw_rad=best[:,2], linear_mps=best[:,3], angular_rps=best[:,4],
            raw=dict(native_xy_yaw_v_w=best, candidates=trajectories[0], scores=scores[0], dt_s=self.model.plan_dt))


class IPlanner(Backend):
    def __init__(self, key):
        super().__init__(key)
        sys.path.insert(0, str(self.project/'iplanner'))
        from iplanner.ip_algo import IPlannerAlgo
        original_load = torch.load
        def load_released_network(*args, **kwargs):
            # The official release serializes the complete PlannerNet object.
            kwargs.setdefault('weights_only', False)
            return original_load(*args, **kwargs)
        torch.load = load_released_network
        try:
            self.model = IPlannerAlgo(argparse.Namespace(model_save=str(self.checkpoint), crop_size=[360,640],
                sensor_offset_x=self.camera_parameters.get('sensor_offset_x',.30),
                sensor_offset_y=self.camera_parameters.get('sensor_offset_y',0.)))
        finally:
            torch.load = original_load
        self.model.net.eval()

    def act(self, arrays, request):
        depth = np.asarray(arrays['depth_m'], np.float32).copy()
        depth[depth > 10.] = 0.
        goal = torch.tensor([[*arrays['goal_forward_left_m'],0.]], dtype=torch.float32)
        keys, trajectory, fear, _ = self.model.plan(depth, goal)
        return spatial(trajectory[0], xyz=True, raw=dict(keypoints=numpy(keys), fear=numpy(fear), selected_xyz=numpy(trajectory[0])))


class UniNaVid(Backend):
    def __init__(self,key):
        super().__init__(key)
        from offline_eval_uninavid import UniNaVid_Agent
        self.model=UniNaVid_Agent(str(self.checkpoint))
        self.last_usage=None
        original=self.model.model.generate
        def generate(*args,**kwargs):
            output=original(*args,**kwargs)
            input_ids=args[0] if args else kwargs.get('input_ids')
            ids=output.sequences if hasattr(output,'sequences') else output
            self.last_usage=dict(input_tokens=None,output_tokens=max(0,int(ids.shape[-1]-input_ids.shape[-1])),
                cached_input_tokens=None,input_tokens_reason='native multimodal/cache expansion is not exposed',
                source='actual Hugging Face generation token IDs')
            return output
        self.model.model.generate=generate

    def reset(self,request):
        super().reset(request);self.instruction=request['instruction'];self.model.reset();self.last_usage=None

    def act(self,arrays,request):
        prediction=self.model.act({'observations':arrays['rgb'],'instruction':self.instruction})
        actions=prediction['actions']
        if not actions or any(a not in ('forward','left','right','stop') for a in actions):
            raise ValueError('Uni-NaVid returned an invalid native action sequence: '+str(actions))
        if 'stop' in actions:
            return dict(kind='stop',raw=prediction,usage=self.last_usage)
        return dict(kind='discrete',actions=actions,distance_m=.5,turn_deg=30.,raw=prediction,usage=self.last_usage)


class LightNav(Backend):
    def __init__(self,key):
        super().__init__(key)
        from lightnav.tracking import build_tracking_agent
        self.model=build_tracking_agent(model_path=str(self.checkpoint),backend='hf',
            device='cuda',max_new_tokens=8,task_key='vlnce')
        self.last_usage=None
        original=self.model.engine.bundle.model.generate
        def generate(*args,**kwargs):
            output=original(*args,**kwargs)
            input_ids=args[0] if args else kwargs.get('input_ids')
            ids=output.sequences if hasattr(output,'sequences') else output
            self.last_usage=dict(input_tokens=int(input_ids.shape[-1]),
                output_tokens=max(0,int(ids.shape[-1]-input_ids.shape[-1])),cached_input_tokens=None,
                source='actual Hugging Face generation token IDs')
            return output
        self.model.engine.bundle.model.generate=generate

    def reset(self,request):
        super().reset(request);self.instruction=request['instruction'];self.model.reset(instruction=self.instruction)
        self.next_frame=0.;self.last_usage=None

    def observe(self,arrays,request):
        if request['sim_time_s']+1e-7>=self.next_frame:
            self.model.observe(arrays['rgb'])
            while self.next_frame<=request['sim_time_s']+1e-7:self.next_frame+=.25

    def act(self,arrays,request):
        self.observe(arrays,request)
        points,raw,milliseconds=self.model.predict_waypoints(self.instruction,task_type='vlnce_traj')
        if np.all(np.asarray(points)==0.):
            return dict(kind='stop',raw={'text':raw,'native_xy_yaw':points},usage=self.last_usage)
        result=spatial(points,xyyaw=True,raw=dict(text=raw,native_xy_yaw=points,native_model_latency_ms=milliseconds))
        result['usage']=self.last_usage
        return result


class LoGoPlanner(NavDP):
    def __init__(self,key):
        Backend.__init__(self,key)
        import policy_agent
        from .logo_history import released_policy_ast, select_history, load_policy_state
        cls=released_nodes(policy_agent.__file__,['LoGoPlanner_Agent'],
            dict(vars(policy_agent),_socialnav_select_history=select_history,
                 _socialnav_load_policy_state=load_policy_state),
            transform=released_policy_ast)['LoGoPlanner_Agent']
        self.agent=cls(self.camera_intrinsic,
                                   navi_model=str(self.checkpoint),device=self.device)

    def act(self,arrays,request):
        goal=np.array([[*arrays['goal_forward_left_m'],0.]],np.float32)
        with torch.no_grad():
            result=self.agent.step_pointgoal(goal,arrays['rgb'][None],arrays['depth_m'][None,...,None])
        return spatial(result[0][0],xyz=True,raw=dict(selected_xyz=result[0][0],
                       candidates=result[1],critic_scores=result[2],sub_pointgoal=result[4]))


class DictNamespace(argparse.Namespace):
    def __init__(self,**values):
        for key,value in values.items():
            setattr(self,key,DictNamespace(**value) if isinstance(value,dict) else value)


class CityWalker(Backend):
    def __init__(self,key):
        super().__init__(key)
        from model.citywalker_feat import CityWalkerFeat
        # The released Lightning checkpoint refers to this data-only class in __main__.
        import __main__
        __main__.DictNamespace=DictNamespace
        with torch.serialization.safe_globals([(DictNamespace,'__main__.DictNamespace')]):
            release=torch.load(self.checkpoint,map_location='cpu',weights_only=True)
        self.cfg=DictNamespace(**release['hyper_parameters'])
        with dinov2_main(pretrained=False):
            self.model=CityWalkerFeat(self.cfg)
        self.model.load_state_dict({k.removeprefix('model.'):v for k,v in release['state_dict'].items()},strict=True)
        self.model.to(self.device).eval()

    def reset(self,request):
        super().reset(request)
        self.frames=deque(maxlen=self.cfg.model.obs_encoder.context_size)
        self.poses=deque(maxlen=self.cfg.model.obs_encoder.context_size)
        self.next_frame=0.
        # The release trains with a per-video mean displacement. Online evaluation
        # has no future video: explicitly bind 1 m/s / native 1 Hz as fixed scale.
        self.step_scale=1./self.cfg.data.target_fps

    def act(self,arrays,request):
        pose=np.asarray(arrays['odometry_pose'])
        if not self.frames or request['sim_time_s']+1e-7>=self.next_frame:
            self.frames.append(arrays['rgb'].copy());self.poses.append(pose.copy())
            self.next_frame=request['sim_time_s']+1./self.cfg.data.target_fps
        frames=[self.frames[0]]*(self.frames.maxlen-len(self.frames))+list(self.frames)
        poses=[self.poses[0]]*(self.poses.maxlen-len(self.poses))+list(self.poses)
        # Native camera-plane coordinates are right (X), forward (Z).
        delta=np.asarray(poses)[:,:2]-pose[:2]
        c,s=math.cos(pose[3]),math.sin(pose[3])
        forward=delta[:,0]*c+delta[:,1]*s
        left=-delta[:,0]*s+delta[:,1]*c
        goal=arrays['goal_forward_left_m']
        cord=np.concatenate([np.stack([-left,forward],axis=-1),[[-goal[1],goal[0]]]])/self.step_scale
        images=torch.as_tensor(np.asarray(frames),device=self.device,dtype=torch.float32).permute(0,3,1,2)[None]/255.
        with torch.no_grad():
            output=self.model(images,torch.as_tensor(cord,device=self.device,dtype=torch.float32)[None])
        raw=numpy(output[0][0])*self.step_scale
        return spatial(np.stack([raw[:,1],-raw[:,0]],axis=-1),raw=dict(native_camera_xz_m=raw,
            native_arrival_logit=numpy(output[1]),online_step_scale_m=self.step_scale,history_hz=self.cfg.data.target_fps))


class NavOL(Backend):
    def __init__(self,key):
        super().__init__(key)
        sys.path[:0] = [str(self.project/'source'/name) for name in ('navol', 'rsl_rl', 'torchinterp1d')]
        from .navol_inference import NavOLInference
        from .navol_adapter import initialization_path
        initialization = initialization_path(ROOT)
        original = torch.compile
        torch.compile = lambda fn, *args, **kwargs: fn
        try:
            self.model = NavOLInference(self.checkpoint, initialization, self.device)
        finally:
            torch.compile = original

    def reset(self,request):
        super().reset(request)
        self.model.reset()

    def act(self,arrays,request):
        result = self.model.step(arrays['rgb'], arrays['depth_m'],
                                 [*arrays['goal_forward_left_m'], 0.])
        from .navol_adapter import centered_trajectories
        xy,raw=centered_trajectories(result)
        return spatial(xy,raw=raw)


def sdpa_factory(cls):
    from types import SimpleNamespace
    def load(*args,**kwargs):
        kwargs['attn_implementation']='sdpa'
        return cls.from_pretrained(*args,**kwargs)
    return SimpleNamespace(from_pretrained=load)


class NaVIDA(Backend):
    def __init__(self,key):
        super().__init__(key)
        from transformers import AutoProcessor,GenerationConfig,Qwen2_5_VLForConditionalGeneration
        from qwen_vl_utils import process_vision_info
        from PIL import Image
        from collections import Counter
        import base64,io
        def encode_image_base64(image):
            buffer=io.BytesIO();image.save(buffer,format='JPEG')
            return base64.b64encode(buffer.getvalue()).decode()
        ns=dict(globals(),**locals());ns.update(SYSTEM_PROMPT='You are a helpful assistant.',
            Qwen2_5_VLForConditionalGeneration=sdpa_factory(Qwen2_5_VLForConditionalGeneration))
        cls=released_nodes(self.project/'src/eval/eval.py',['NaVIDA_Agent'],ns)['NaVIDA_Agent']
        from .navida_adapter import HISTORY_WINDOW
        self.agent=cls(str(self.checkpoint),None,tempfile.mkdtemp(prefix='navida-',dir='/dev/shm'),25,15,HISTORY_WINDOW,.5,require_map=False)
        predict=self.agent.predict_inference
        def capture_text():
            self.last_generation=predict()
            return self.last_generation
        self.agent.predict_inference=capture_text
        record_generation(self,self.agent.model)

    def reset(self,request):
        super().reset(request);self.agent.reset();self.instruction=request['instruction'];self.observation_count=0;self.last_generation=None

    def act(self,arrays,request):
        from .navida_adapter import REVISION, history_evidence
        self.last_usage=None;self.last_generation=None;self.observation_count+=1
        action=self.agent.act({'rgb':arrays['rgb'],'instruction':{'text':self.instruction}}, {},'benchmark')['action']
        return dict(kind='discrete',actions=[{0:'stop',1:'forward',2:'left',3:'right'}[action]],
                    distance_m=.25,turn_deg=15.,usage=self.last_usage,raw=dict(action_id=action,
                        generated_text=self.last_generation,adapter_revision=REVISION,
                        **history_evidence(self.agent,self.observation_count)))


class JanusVLN(Backend):
    def __init__(self,key):
        super().__init__(key)
        sys.path.insert(0,str(self.project/'src'))
        from transformers import AutoConfig,AutoProcessor,AutoTokenizer
        from PIL import Image
        import base64
        from io import BytesIO
        from qwen_vl_utils import extract_vision_info
        from qwen_vl.model.vggt.utils.load_fn import load_and_preprocess_images
        from qwen_vl.model.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGenerationForJanusVLN
        ns=dict(globals(),**locals());ns.update(min_pixels=28*28,max_pixels=1605632,
            Qwen2_5_VLForConditionalGenerationForJanusVLN=sdpa_factory(Qwen2_5_VLForConditionalGenerationForJanusVLN))
        cls=released_nodes(self.project/'src/evaluation.py',['JanusVLN_Inference'],ns)['JanusVLN_Inference']
        self.agent=cls(str(self.checkpoint),device=self.device)
        from qwen_vl.model.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision
        from .vision_attention import install,CompactKVCache,install_chunked_rope,install_cache_offload
        count=install(self.agent.model.visual,apply_rotary_pos_emb_vision)
        self.agent.model.kv_cache_vggt=CompactKVCache(self.agent.model.kv_cache_vggt)
        print(f'JanusVLN visual attention: {count} layers use independent packed 4-D SDPA sequences',flush=True)
        offload_layers=int(os.environ.get('SOCIALNAV_JANUS_KV_OFFLOAD_LAYERS','0'))
        if offload_layers:
            rope=install_chunked_rope(self.agent.model.vggt.aggregator)
            cache=install_cache_offload(self.agent.model.vggt.aggregator,layers=offload_layers)
            print(f'JanusVLN VGGT RoPE: at most {rope["max_tokens"]} tokens per temporary; cache frames unchanged',flush=True)
            print(f'JanusVLN VGGT cache: {cache["offloaded_layers"]}/{cache["total_layers"]} layers staged on CPU; frames/dtype unchanged',flush=True)
        record_generation(self,self.agent.model)

    def reset(self,request):
        super().reset(request);self.history=[];self.instruction=request['instruction'];self.last_usage=None
        self.agent.model.past_key_values_vggt=None

    def act(self,arrays,request):
        from PIL import Image
        from .janus_history import REVISION,frame_indices
        self.history.append(Image.fromarray(arrays['rgb']))
        ids=frame_indices(len(self.history))
        text=self.agent.call_model([self.history[i] for i in ids],self.instruction,len(self.history)-1)[0]
        mapping={'MOVE_FORWARD':'forward','TURN_LEFT':'left','TURN_RIGHT':'right','STOP':'stop'}
        actions=[mapping[v] for v in re.findall('MOVE_FORWARD|TURN_LEFT|TURN_RIGHT|STOP',text)]
        if not actions:raise ValueError('No valid native JanusVLN action: '+text)
        return dict(kind='discrete',actions=actions,distance_m=.25,turn_deg=15.,usage=self.last_usage,
            raw=dict(text=text,history_frame_indices=ids,history_frames=len(ids)-1,
                current_frame_included=True,adapter_revision=REVISION))


class InternVLA(Backend):
    def __init__(self,key):
        super().__init__(key)
        sys.path.insert(0,str(self.project/'internnav/model/encoder'))
        # This package initializer registers unrelated CMA/CLIP encoders. Direct
        # N1 inference uses only the actual navdp/depth modules below, so expose
        # the released package path without running simulator-wide registration.
        import types,importlib.machinery
        namespace=types.ModuleType('internnav.model.encoder')
        namespace.__path__=[str(self.project/'internnav/model/encoder')]
        namespace.__spec__=importlib.machinery.ModuleSpec(namespace.__name__,loader=None,is_package=True)
        namespace.__spec__.submodule_search_locations=namespace.__path__
        sys.modules[namespace.__name__]=namespace
        from transformers import AutoProcessor
        from PIL import Image
        from datetime import datetime
        from internnav.model.basemodel.internvla_n1.internvla_n1 import InternVLAN1ForCausalLM
        from internnav.model.basemodel.internvla_n1 import internvla_n1_arch
        from internnav.model.utils.vln_utils import S2Output,split_and_clean,traj_to_actions
        from types import SimpleNamespace
        internvla_n1_arch.MODEL_PATH_TO=str(ROOT/'_shared/weights/depth-anything-v2-small')
        if key=='internvla-n1':
            from internnav.model.encoder import navdp_backbone
            for cls in [navdp_backbone.DAT_RGBD_Patch_Backbone,navdp_backbone.RGBDBackbone]:
                defaults=cls.__init__.__defaults__
                if defaults:
                    cls.__init__.__defaults__=tuple(str(ROOT/'_shared/weights/depth-anything-v2-small/depth_anything_v2_metric_hypersim_vits.pth')
                        if v=='checkpoints/depth_anything_v2_vits.pth' else v for v in defaults)
        if key=='dualvln':
            from internnav.model.basemodel.internvla_n1 import nextdit_traj
            from internnav.model.basemodel.internvla_n1.nextdit_traj import LuminaNextDiT2DModel
            # Gradient checkpointing is a training-only optimization. The release
            # calls an old diffusers callback signature during construction;
            # keep inference in its normal non-checkpointed evaluation path.
            LuminaNextDiT2DModel.enable_gradient_checkpointing=lambda self,*a,**kw:None
            feed_forward=nextdit_traj.LuminaFeedForward
            def released_feed_forward(*args,**kwargs):
                # The released tensor width is 1024 (= 2/3 * 4 * 384).
                # New diffusers removed that historical inner-dimension factor.
                kwargs['inner_dim']=int(kwargs['inner_dim']*2/3)
                return feed_forward(*args,**kwargs)
            nextdit_traj.LuminaFeedForward=released_feed_forward
        def load_native(*args,**kwargs):
            config=InternVLAN1ForCausalLM.config_class.from_pretrained(args[0])
            # The original N1 checkpoint predates the explicit system1 field;
            # its trained model.navdp.* tensors identify the native navdp backend.
            if not hasattr(config,'system1') and hasattr(config,'navdp'):config.system1='navdp_async'
            kwargs.update(config=config,attn_implementation='sdpa',output_loading_info=True)
            model,info=InternVLAN1ForCausalLM.from_pretrained(*args,**kwargs)
            if info.get('missing_keys'):raise RuntimeError('Uninitialized native inference tensors: '+str(info['missing_keys'][:12]))
            return model
        ns=dict(globals(),**locals());ns.update(DEFAULT_IMAGE_TOKEN='<image>',InternVLAN1ForCausalLM=SimpleNamespace(from_pretrained=load_native))
        cls=released_nodes(self.project/'internnav/agent/internvla_n1_agent_realworld.py',['InternVLAN1AsyncAgent'],ns)['InternVLAN1AsyncAgent']
        self.agent=cls(argparse.Namespace(device=self.device,model_path=str(self.checkpoint),resize_w=384,resize_h=384,num_history=8,plan_step_gap=4))
        self.agent.save_dir=tempfile.mkdtemp(prefix=key+'-',dir='/dev/shm')
        record_generation(self,self.agent.model)

    def reset(self,request):
        super().reset(request);self.agent.reset();self.instruction=request['instruction'];self.last_usage=None

    @torch.no_grad()
    def act(self,arrays,request):
        depth=arrays['depth_m']
        k=np.eye(4);k[:3,:3]=arrays['intrinsic']
        # Native real-world agent currently stores pose but does not use it for
        # language or trajectory prediction; no absolute world coordinates supplied.
        self.last_usage=None
        result=self.agent.step(arrays['rgb'],depth,np.eye(4),self.instruction,k)
        outputs=[self.agent.llm_output];continuation=False
        if result.output_action == [5]:
            # The released real-world HTTP driver handles this reasoning token
            # by continuing with the same observation and look_down=True. It
            # does not move the robot or rotate the physical camera.
            first_usage=self.last_usage
            result=self.agent.step(arrays['rgb'],depth,np.eye(4),self.instruction,k,look_down=True)
            outputs.append(self.agent.llm_output);continuation=True
            if first_usage and self.last_usage:
                self.last_usage={name:first_usage[name]+self.last_usage[name]
                    for name in ('input_tokens','output_tokens') if name in first_usage and name in self.last_usage}
            else:self.last_usage=None
        if result.output_action is not None:
            actions=result.output_action
            if 5 in actions:raise ValueError('Native real-world continuation returned another LOOK_DOWN without an executable output')
            if not actions:raise ValueError('Native InternVLA produced no executable action')
            return dict(kind='discrete',actions=[{0:'stop',1:'forward',2:'left',3:'right'}[a] for a in actions],
                        distance_m=.25,turn_deg=15.,usage=self.last_usage,
                        raw=dict(text=self.agent.llm_output,native_texts=outputs,realworld_look_down_continuation=continuation))
        if result.output_trajectory is None:raise ValueError('Native InternVLA produced no action or trajectory')
        output=spatial(result.output_trajectory,raw=dict(text=self.agent.llm_output,pixel_goal=result.output_pixel,
            native_texts=outputs,realworld_look_down_continuation=continuation))
        output['usage']=self.last_usage
        return output


class NavGPT(Backend):
    def __init__(self,key):
        super().__init__(key)
        from navgpt.vla.agent import NavGPTVLA
        self.agent=NavGPTVLA(str(self.checkpoint),view_num=4,attn_implementation='sdpa')
        from navgpt.planner.tools.vla_client import suggests_arrival
        self.suggests_arrival=suggests_arrival

    def reset(self,request):
        super().reset(request);self.agent.reset();self.instruction=request['instruction'];self.streak=0

    def act(self,arrays,request):
        points=self.agent.act([arrays['rgb'],arrays['rgb_right'],arrays['rgb_back'],arrays['rgb_left']],self.instruction)
        self.streak=self.streak+1 if self.suggests_arrival(points) else 0
        raw=dict(native_xy_yaw=points,arrival_streak=self.streak,stop_source='released VLA-only controller: two collapsed-horizon predictions')
        if self.streak>=2:return dict(kind='stop',raw=raw)
        return spatial(points,xyyaw=True,raw=raw)


class SocialMap(Backend):
    def needs_observation(self):
        return getattr(self, 'remaining', 0) == 0

    def __init__(self,key):
        super().__init__(key)
        source=self.project/'socialnav-map';sys.path.insert(0,str(self.project/'deployment/vendor'));sys.path.insert(0,str(source))
        import skimage.morphology
        import quaternion
        from types import SimpleNamespace
        from torchvision import transforms
        from PIL import Image
        from HumanTrajectoryPredictor import HumanTrajectoryPredictor
        # Color/category constants are referenced only by disabled semantic
        # visualization. Occupancy mapping keeps the released reset's zero
        # category channels; RGB-D people enter the separate social predictor.
        import utils.pose as pu
        import utils.visualization as vu
        from utils.fmm_planner import FMMPlanner
        from model import Semantic_Mapping
        from arguments import get_args
        import shutil
        argv=sys.argv;sys.argv=['native_static','--num_processes','1','--auto_gpu_config','0','--global_downscaling','1',
            '--env_frame_height','360','--frame_height','90','--hfov','90','--camera_height','.56']
        if self.camera_profile:
            sys.argv=['native_static','--num_processes','1','--auto_gpu_config','0','--global_downscaling','1']
            for name,value in self.camera_parameters.items():
                sys.argv.extend(['--'+name,str(value)])
        try:self.args=get_args()
        finally:sys.argv=argv
        self.args.device=torch.device(self.device);self.args.visualize=0;self.args.print_images=0
        self.work=tempfile.mkdtemp(prefix='socialmap-',dir='/dev/shm');self.args.dump_location=self.work
        self.mapper=Semantic_Mapping(self.args).to(self.device).eval()
        ns=dict(globals(),**locals());ns['habitat']=SimpleNamespace(Env=object)
        classes=released_nodes(source/'socialmap_agent_ronghe.py',['UnTrapHelper','HM3D_Objnav_Agent'],ns)
        # This bridge exposes actual own odometry, RGB-D and the PointGoal.
        # Other agents are supplied only by the RGB-D perception frontend.
        class SensorBridge:
            def __init__(bridge):bridge.sim=bridge
            def reset(bridge):return bridge.observation
            def get_agent_state(bridge,index=0):
                if index!=0:raise IndexError('Simulator pedestrian state is not a policy input')
                return SimpleNamespace(position=bridge.position,rotation=bridge.rotation)
        self.env=SensorBridge();self.agent=classes['HM3D_Objnav_Agent'](self.env,self.args)
        self.agent.base_inference1_path=self.work
        self.SimpleNamespace=SimpleNamespace;self.quaternion=quaternion
        from baselines.native.socialmap_perception import RGBDPeople,weights_path
        self.people=RGBDPeople(weights_path(ROOT),self.device,self.camera_profile,
            threshold=self.args.sem_pred_prob_thr,evidence=Path(os.environ['SOCIALNAV_MODEL_LOG_DIRECTORY'])/'perceived_humans.jsonl')
        self.agent.get_same_height_agents_with_orientation=self.people.agent_states
        self.agent._world_to_global_map_coords_for_humans=self._human_map_position
        self.native_orientation_prediction=self.agent.predict_orientation_based_trajectory
        self.agent.predict_orientation_based_trajectory=self._observed_orientation_prediction

    def _human_map_position(self,world_position):
        from baselines.native.socialmap_adapter import human_map_position
        return human_map_position(world_position,self.people.origin,self.args.map_size_cm)

    def _observed_orientation_prediction(self,info):
        if info.get('orientation_observed'):
            return self.native_orientation_prediction(info)
        point=self._human_map_position([info['position'][0],0.,info['position'][1]])
        return [list(point)]*self.agent.prediction_steps

    def reset(self,request):
        super().reset(request);self.initialized=False;self.remaining=0;self.command=[0.,0.];self.people.reset()

    def act(self,arrays,request):
        if self.remaining:
            self.remaining-=1
            return dict(kind='velocity',velocity_mps_rps=self.command,raw=dict(primitive_continuation=True))
        from baselines.native.socialmap_adapter import (
            REVISION, goal_map_position, normalized_depth, reset_depth_input)
        pose=np.asarray(arrays['odometry_pose']);goal=arrays['goal_forward_left_m']
        self.env.position=np.array([-pose[1],pose[2],-pose[0]])
        self.env.rotation=np.quaternion(math.cos(pose[3]/2),0.,math.sin(pose[3]/2),0.)
        depth=normalized_depth(arrays['depth_m'],self.args.min_depth,self.args.max_depth)
        self.env.observation={'agent_0_articulated_agent_jaw_rgb':arrays['rgb'],
                              'agent_0_articulated_agent_jaw_depth':reset_depth_input(
                                  arrays['depth_m'],self.args.min_depth,self.args.max_depth)[...,None]}
        if not self.initialized:
            c,s=math.cos(pose[3]),math.sin(pose[3])
            gx=pose[0]+goal[0]*c-goal[1]*s;gy=pose[1]+goal[0]*s+goal[1]*c
            self.env.current_episode=self.SimpleNamespace(goals=[self.SimpleNamespace(position=np.array([-gy,pose[2],-gx]))])
            previous=os.getcwd();os.chdir(self.work)
            try:obs,_,_=self.agent.reset(0)
            finally:os.chdir(previous)
            self.agent.goal_global_map_pos=goal_map_position(goal,self.args.map_size_cm)
            n=self.args.map_size_cm//self.args.map_resolution
            self.map=torch.zeros((1,self.args.num_sem_categories+4,n,n),device=self.device)
            self.map_pose=torch.tensor([[self.args.map_size_cm/200.,self.args.map_size_cm/200.,0.]],device=self.device)
            self.previous_pose=pose.copy();self.initialized=True
        else:
            raw=np.concatenate([arrays['rgb'],depth[...,None],
                                np.zeros((*arrays['rgb'].shape[:2],1))],axis=-1).transpose(2,0,1)
            obs=torch.as_tensor(self.agent._preprocess_obs(raw)[None],device=self.device,dtype=torch.float32)
        if not torch.is_tensor(obs):obs=torch.as_tensor(obs,device=self.device,dtype=torch.float32)
        old=self.previous_pose;delta=pose[:2]-old[:2];c,s=math.cos(old[3]),math.sin(old[3])
        relative=torch.tensor([[delta[0]*c+delta[1]*s,-delta[0]*s+delta[1]*c,pose[3]-old[3]]],device=self.device,dtype=torch.float32)
        self.previous_pose=pose.copy();self.agent.position=self.env.position;self.agent.rotation=self.env.rotation
        self.people.update(arrays['rgb'],arrays['depth_m'],arrays['intrinsic'],pose,request['sim_time_s'])
        pitch=self.camera_profile['views'][0]['pose']['pitch_up_deg'] if self.camera_profile else -10.
        with torch.no_grad():_,self.map,_,self.map_pose=self.mapper(obs,relative,self.map,self.map_pose,np.array([pitch]))
        n=self.map.shape[-1];planner_pose=np.r_[numpy(self.map_pose[0]),0,n,0,n]
        self.agent.last_loc=list(self.agent.curr_loc)
        action=self.agent._plan(dict(map_pred=numpy(self.map[0,0]),exp_pred=numpy(self.map[0,1]),pose_pred=planner_pose))
        self.agent.last_action=action;self.agent.timestep+=1
        if action==1:self.command=[.5,0.];ticks=5
        elif action in (2,3):
            ticks=math.ceil(math.radians(self.args.turn_angle)/.5/.1)
            self.command=[0.,math.radians(self.args.turn_angle)/(ticks*.1)*(1 if action==2 else -1)]
        else:self.command=[0.,0.];ticks=1
        self.remaining=ticks-1
        # Small presentation map is derived only from this policy's depth map.
        image=(numpy(self.map[0,0]).clip(0,1)*255).astype(np.uint8)
        cv2.imwrite(str(Path(self.work)/'occupancy.png'),image)
        raw=dict(native_action_id=int(action),
            observed_occupancy_fraction=float((image>0).mean()),observed_human_count=len(self.people.visible),
            human_state_source='RGB-D_estimate',human_detection_count=self.people.last_detections,
            mapper='released Semantic_Mapping',planner='released HM3D_Objnav_Agent._plan',camera_height_m=self.args.camera_height,
            adapter_revision=REVISION,goal_map_row_column_m=list(self.agent.goal_global_map_pos))
        return dict(kind='stop',raw=raw) if action==0 else dict(kind='velocity',velocity_mps_rps=self.command,raw=raw)


class OmniNav(Backend):
    def __init__(self,key):
        super().__init__(key)
        sys.path.insert(0,str(self.project/'train_code/transformers-main/src'))
        from transformers import AutoProcessor,AutoTokenizer,AutoConfig,Qwen2_5_VLForConditionalGeneration
        from qwen_vl_utils import process_vision_info
        from safetensors.torch import load_file
        from PIL import Image
        from scipy.spatial.transform import Rotation as R
        ns=dict(globals(),**locals());ns.update(flow_match=True,SAVE_RANDER_IMG=False,PREDICT_SCALE=.3,
            MAX_HISTORY_FRAMES=20,magic_crop=False,NUM_CURRENT_IMAGE=3,INPUT_IMG_SIZE=(640,569),
            HISTORY_RESIZE_RATIO=.25,NUM_ACTION_TRUNK=5,NUM_EXCUTE_ACTION_IN_TRUNK=1,
            deepcopy=copy.deepcopy,Qwen2_5_VLForConditionalGeneration=sdpa_factory(Qwen2_5_VLForConditionalGeneration))
        nodes=released_nodes(self.project/'infer_r2r_rxr/agent/waypoint_agent.py',['QwenModel','Waypoint_Agent'],ns)
        self.agent=nodes['Waypoint_Agent'](str(self.checkpoint),tempfile.mkdtemp(prefix='omninav-',dir='/dev/shm'),require_map=False)
        # The bundled custom transformer must expose the action-former forward.
        import inspect
        if 'action_former' not in inspect.signature(self.agent.model.model.forward).parameters:
            raise RuntimeError('OmniNav requires its released custom transformer implementation')

    def reset(self,request):
        super().reset(request);self.agent.reset();self.instruction=request['instruction']

    @torch.no_grad()
    def act(self,arrays,request):
        obs=dict(front=arrays['rgb'],left=arrays['rgb_left'],right=arrays['rgb_right'],
            pose=dict(position=[0.,0.,0.],rotation=[1.,0.,0.,0.]),instruction={'text':self.instruction})
        result=self.agent.act(obs,{},'benchmark')
        if result['arrive_pred']>0:return dict(kind='stop',raw=result)
        # The published evaluator uses radius from waypoint zero and theta from
        # recover_angle[0], rather than the direction of the decoded XY points.
        from .omni_polar import first_polar_waypoint
        pose,raw=first_polar_waypoint(result)
        return spatial(pose,xyyaw=True,raw=raw)


class SocialNav(CityWalker):
    def __init__(self,key):
        Backend.__init__(self,key)
        sys.path.insert(0,str(self.project/'transformers/src'))
        import transformers.utils.import_utils as import_utils
        import_utils._kernels_available=False
        # Isolate the optional Hub kernel plugin inherited from the shared base
        # environment. Its newer Hub API is incompatible with the released fork;
        # the model uses the native PyTorch/SDPA path when this plugin is absent.
        previous=sys.modules.get('kernels','__absent__');sys.modules['kernels']=None
        try:
            SocialNavModel=python_file(self.project/'utils/citywalker.py','released_socialnav_citywalker').SocialNavModel
            self.model=SocialNavModel(str(self.checkpoint),device=self.device,flow_steps=5)
        finally:
            if previous=='__absent__':sys.modules.pop('kernels',None)
            else:sys.modules['kernels']=previous
        # The released loader re-initializes action-expert tensors (AMAP-EAI/SocialNav#10).
        from .socialnav_weights import restore_released_action_expert
        self.weight_restoration=restore_released_action_expert(self.model.model,self.checkpoint)
        print('SocialNav action expert restoration:',json.dumps(
            {k:v for k,v in self.weight_restoration.items() if k!='restored_keys'}),flush=True)

        # This evaluation instance owns immutable image tensors for one history.
        # The released encoder depends only on those pixels and their patch grid.
        self.visual_features = None
        if self.model.model_type == 'qwen2_5_vl':
            from functools import lru_cache
            backbone = self.model.model.model
            self.visual_features = lru_cache(maxsize=1)(backbone.get_image_features)
            backbone.get_image_features = self.visual_features

    def reset(self,request):
        Backend.reset(self,request);self.frames=deque(maxlen=5);self.poses=deque(maxlen=5);self.next_frame=0.;self.step_scale=1.
        self.prepared_history = None
        if self.visual_features is not None:
            self.visual_features.cache_clear()

    def act(self,arrays,request):
        from PIL import Image
        from baselines.native.socialnav_history import infer_prepared, prepare_history
        pose=np.asarray(arrays['odometry_pose'])
        # Checkpoint exposes the CityWalker sample interface, not an online prompt
        # template. This explicit adapter prompt is retained for reproducibility.
        prompt=('Predict five future navigation waypoints from these historical camera observations. '
                'Historical positions: <input_pos1> <input_pos2> <input_pos3> <input_pos4> <input_pos5>. '
                'Navigation target: <input_target>. <flow_matching_policy>')
        if not self.frames or request['sim_time_s']+1e-7>=self.next_frame:
            self.frames.append(Image.fromarray(arrays['rgb'].copy()))
            self.poses.append(pose.copy())
            self.next_frame = request['sim_time_s'] + 1.
            history = [self.frames[0]] * (5 - len(self.frames)) + list(self.frames)
            if self.visual_features is not None:
                self.visual_features.cache_clear()
            self.prepared_history = prepare_history(self.model, history, prompt)
        poses=[self.poses[0]]*(5-len(self.poses))+list(self.poses)
        delta=np.asarray(poses)[:,:2]-pose[:2];c,s=math.cos(pose[3]),math.sin(pose[3])
        cord=np.stack([delta[:,0]*s-delta[:,1]*c,delta[:,0]*c+delta[:,1]*s],axis=-1)
        goal=arrays['goal_forward_left_m'];cord=np.concatenate([cord,[[-goal[1],goal[0]]]])/self.step_scale
        native, arrival = infer_prepared(self.model, self.prepared_history, cord.tolist())
        native=native*self.step_scale
        return spatial(np.stack([native[:,1],-native[:,0]],axis=-1),raw=dict(native_camera_xz_m=native,
            arrival_logit=arrival,online_step_scale_m=self.step_scale,prompt=prompt,
            weight_restoration_revision=self.weight_restoration['revision'],
            restored_action_tensors=self.weight_restoration['restored_tensors']))


def python_file(path,name):
    import importlib.util
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module)
    return module


class Falcon(Backend):
    def needs_observation(self):
        return not getattr(self,'stopped',False) and getattr(self,'remaining',0)==0

    def __init__(self,key):
        super().__init__(key)
        import pickle,types,typing
        import torch.nn as nn
        import torch.nn.functional as F
        from gym import spaces
        from types import SimpleNamespace
        # Checkpoints bundle simulator config dataclasses. Their data is irrelevant
        # to inference; do not import Habitat/Isaac just to unpickle that metadata.
        class ConfigBag:pass
        class NativeUnpickler(pickle.Unpickler):
            def find_class(self,module,name):
                if module.startswith(('habitat','falcon')):return ConfigBag
                return super().find_class(module,name)
        pm=types.ModuleType('native_checkpoint_pickle');pm.Unpickler=NativeUnpickler;pm.load=pickle.load;pm.loads=pickle.loads
        release=torch.load(self.checkpoint,map_location='cpu',weights_only=False,pickle_module=pm)
        state=release[0]['state_dict']
        base=self.project/'habitat-baselines/habitat_baselines'
        resnet=python_file(base/'rl/ddppo/policy/resnet.py','released_falcon_resnet')
        RunningMeanAndVar=python_file(base/'rl/ddppo/policy/running_mean_and_var.py','released_falcon_rmv').RunningMeanAndVar
        TensorDict=python_file(base/'common/tensor_dict.py','released_falcon_tensordict').TensorDict
        ns=dict(globals(),**locals(),**{k:getattr(typing,k) for k in ['Optional','Tuple','List']})
        ns.update(PackedSequence=torch.nn.utils.rnn.PackedSequence)
        path=base/'rl/models/rnn_state_encoder.py';tree=ast.parse(path.read_text())
        names=[n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
        ns.update(released_nodes(path,names,ns))
        sensor_ids={'IntegratedPointGoalGPSAndCompassSensor':'pointgoal_with_gps_compass',
            'ObjectGoalSensor':'objectgoal','EpisodicGPSSensor':'gps','PointGoalSensor':'pointgoal',
            'HeadingSensor':'heading','ProximitySensor':'proximity','EpisodicCompassSensor':'compass',
            'ImageGoalSensor':'imagegoal','InstanceImageGoalSensor':'instance_imagegoal'}
        ns.update({name:SimpleNamespace(cls_uuid=uuid) for name,uuid in sensor_ids.items()});ns.update(Net=nn.Module)
        cls=released_nodes(base/'rl/ddppo/policy/resnet_policy.py',['ResNetEncoder','PointNavResNetNet'],ns)['PointNavResNetNet']
        obs_space=spaces.Dict({'depth':spaces.Box(0.,1.,(256,256,1),dtype=np.float32),
            'pointgoal_with_gps_compass':spaces.Box(-np.inf,np.inf,(2,),dtype=np.float32)})
        self.net=cls(obs_space,spaces.Discrete(4),512,2,'LSTM','resnet50',32,False,None)
        # Current upstream constructor adds one extra goal dimension; the released
        # checkpoint and native forward both require distance/cos/sin (three).
        self.net.tgt_embeding=nn.Linear(state['net.tgt_embeding.weight'].shape[1],32)
        self.net.load_state_dict({k[4:]:v for k,v in state.items() if k.startswith('net.')},strict=True)
        self.net.to(self.device).eval()
        self.head=nn.Linear(512,4).to(self.device)
        self.head.load_state_dict({k[len('action_distribution.linear.'):]:v for k,v in state.items() if k.startswith('action_distribution.linear.')},strict=True)

    def reset(self,request):
        super().reset(request);self.hidden=torch.zeros((1,self.net.num_recurrent_layers,512),device=self.device)
        self.prev=torch.zeros((1,1),device=self.device,dtype=torch.long);self.masks=torch.zeros((1,1),device=self.device,dtype=torch.bool)
        self.remaining=0;self.command=[0.,0.]
        self.stopped=False
        self.action_spec=request['action_spec']

    def act(self,arrays,request):
        from baselines.native.falcon_actions import pointgoal_polar,primitive
        if self.stopped:return dict(kind='stop',raw=dict(native_action_id=0,stop_source='released discrete STOP'))
        if self.remaining:
            self.remaining-=1
            return dict(kind='velocity',velocity_mps_rps=self.command,raw=dict(primitive_continuation=True))
        import torch.nn.functional as F
        depth=torch.as_tensor(arrays['depth_m'],device=self.device,dtype=torch.float32)[None,None]/10.
        depth=F.interpolate(depth,size=(256,256),mode='nearest').clamp(0,1).permute(0,2,3,1)
        polar=pointgoal_polar(arrays['goal_forward_left_m'])
        obs=dict(depth=depth,pointgoal_with_gps_compass=torch.as_tensor(polar[None],device=self.device))
        with torch.no_grad():
            features,self.hidden,_=self.net(obs,self.hidden,self.prev,self.masks)
            logits=self.head(features);action=int(torch.distributions.Categorical(logits=logits).sample()[0])
        self.prev[:]=action;self.masks[:]=True
        command=primitive(action,self.action_spec)
        self.stopped=action==0
        self.command=command.get('velocity_mps_rps',[0.,0.]);self.remaining=max(0,command['ticks']-1)
        result=dict(kind=command['kind'],raw=dict(native_action_id=action,logits=numpy(logits[0]),
            pointgoal_polar_m_rad=polar,native_displacement_m=command.get('native_displacement_m',0.),
            native_yaw_increment_rad=command.get('native_yaw_increment_rad',0.),
            control_ticks=command['ticks'],stop_source='released discrete STOP' if self.stopped else None,
            checkpoint='official falcon_hm3d evaluation default falcon_noaux_25.pth',policy='released PointNavResNetNet + released categorical head'))
        if not self.stopped:result['velocity_mps_rps']=self.command
        return result


class ViPlanner(Backend):
    def __init__(self,key):
        super().__init__(key)
        from baselines.native.mmcv_attention import configure
        self.attention_backend=configure()
        sys.path.insert(0,str(self.project/'ros/planner/src'))
        from vip_inference import VIPlannerInference
        from mmdet.apis import init_detector,inference_detector
        from mmdet.evaluation import INSTANCE_OFFSET
        from viplanner.config.coco_sem_meta import get_class_for_id_mmdet
        from viplanner.config.viplanner_sem_meta import VIPlannerSemMetaHandler
        from types import SimpleNamespace
        ns=dict(globals(),**locals());ns['rospy']=SimpleNamespace(logwarn=print)
        cls=released_nodes(self.project/'ros/planner/src/m2f_inference.py',['Mask2FormerInference'],ns)['Mask2FormerInference']
        directory=self.project/'deployment/mask2former'
        self.semantic=cls(str(directory/'mask2former_r50_coco.py'),str(directory/'model.pth'))
        self.model=VIPlannerInference(argparse.Namespace(model_save=str(self.checkpoint.parent),m2f_config_path=''))

    def act(self,arrays,request):
        # Native semantic predictor consumes BGR and emits ViPlanner semantic colors.
        from baselines.native.viplanner_adapter import goal_limit, project_goal
        semantic=self.semantic.predict(arrays['rgb'][...,::-1].copy())
        depth=np.asarray(arrays['depth_m'],np.float32).copy();depth[~np.isfinite(depth)]=0
        if self.camera_profile:depth[depth>self.camera_parameters.get('max_depth',15.)]=0
        body_goal,projection=project_goal([*arrays['goal_forward_left_m'],0.],goal_limit(self.model.train_cfg))
        goal=torch.as_tensor(body_goal[None],dtype=torch.float32)
        camera_transform=None
        if self.camera_profile:
            from baselines.native.camera_profiles import planner_camera_transform
            rotation,offset=planner_camera_transform(self.camera_profile)
            goal=torch.as_tensor((rotation.T@(numpy(goal[0])-offset))[None],dtype=torch.float32)
            camera_transform=rotation,offset
        points,fear=self.model.plan(depth,semantic,goal)
        if camera_transform is not None:
            rotation,offset=camera_transform
            points=(rotation@numpy(points).T).T+offset
        return spatial(points,xyz=True,raw=dict(selected_xyz=points,fear=fear,
            **projection,model_goal_xyz_m=numpy(goal[0]),
            semantic_source='native Mask2Former RGB inference; no ground-truth labels',
            attention_backend=self.attention_backend['implementation']))


BACKENDS = {'flux':Flux, 'navdp':NavDP, 'x-navdp':XNavDP, 'limo':LiMo,
            'flowpilot-dst':FlowPilot, 'iplanner':IPlanner,'uni-navid':UniNaVid,'lightnav-0':LightNav,
            'citywalker':CityWalker,'navol':NavOL,'logoplanner':LoGoPlanner,
            'navid':NaVid,'navila':NaVILA,'streamvln':StreamVLN,'navida':NaVIDA,
            'janusvln':JanusVLN,'internvla-n1':InternVLA,'dualvln':InternVLA,'navgpt-vla':NavGPT,'socialnav-map':SocialMap,
            'omninav':OmniNav,'socialnav':SocialNav,'awarevln':AwareVLN,'falcon':Falcon,'viplanner':ViPlanner}


def load_backend(key):
    torch.set_num_threads(2)
    model = REGISTRY[key]
    for folder in model.get("python_paths", []):
        sys.path.append(str(ROOT/model["project"]/folder))
    for path in (ROOT/model["project"], ROOT/model["source"]):
        sys.path.insert(0, str(path))
    if key not in BACKENDS:
        raise NotImplementedError('Native inference binding is not ready for '+model['name'])
    return BACKENDS[key](key)
