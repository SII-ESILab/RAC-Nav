"""Use MMCV's released PyTorch attention on Hopper, retaining CUDA tensors.

The deployed MMCV wheel has no working sm_90 deformable-attention kernel. Its
extension prints an error and returns an output instead of raising, so ordinary
action validation cannot detect that failure. The official reference operation
uses PyTorch grid_sample and runs on CUDA without that extension.
"""
from pathlib import Path
import os


def configure():
    import torch
    import mmcv.ops.multi_scale_deform_attn as attention
    capability = torch.cuda.get_device_capability(0)
    result = dict(compute_capability=list(capability),implementation='mmcv_compiled_cuda')
    if capability[0] >= 9:
        # MultiScaleDeformableAttention.forward reads this module flag at call
        # time. Only that operator changes; the model and tensors stay on CUDA.
        attention.IS_CUDA_AVAILABLE = False
        reference = attention.multi_scale_deformable_attn_pytorch
        values = torch.arange(40,dtype=torch.float32).reshape(1,5,2,4)/40.
        shapes = torch.tensor([[2,2],[1,1]],dtype=torch.long)
        locations = torch.linspace(.1,.9,48).reshape(1,3,2,2,2,2)
        weights = torch.full((1,3,2,2,2),.25)
        with torch.no_grad():
            expected = reference(values,shapes,locations,weights)
            actual = reference(values.cuda(),shapes.cuda(),locations.cuda(),weights.cuda())
        torch.testing.assert_close(actual.cpu(),expected,rtol=1e-5,atol=1e-6)
        if not actual.is_cuda or not torch.isfinite(actual).all() or not actual.abs().sum()>0:
            raise RuntimeError('MMCV reference CUDA attention self-check failed')
        result.update(implementation='mmcv_official_pytorch_reference_on_cuda',
            self_check_passed=True,max_abs_error=float((actual.cpu()-expected).abs().max()))
    profile = os.environ.get('SOCIALNAV_NATIVE_CAMERA_PROFILE')
    if profile:
        from .common import write_json
        write_json(Path(profile).with_name('native_attention_backend.json'),result)
    print('Native MMCV attention: '+str(result),flush=True)
    return result
