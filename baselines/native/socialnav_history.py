"""Prepare the fixed image history for the released SocialNav evaluation model."""
import torch


@torch.no_grad()
def prepare_history(model, images, user_content):
    content = []
    for img in images:
        content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": user_content})
    messages_for_model = [{"role": "user", "content": content}]

    text = model.processor.apply_chat_template(
        messages_for_model, tokenize=False, add_generation_prompt=True
    ) + "<|im_end|>"

    return model.processor(
        text=text,
        images=images,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

@torch.no_grad()
def infer_prepared(model, inputs, waypoints):
    input_waypoints = torch.tensor(waypoints, dtype=torch.float32).unsqueeze(0).to(model.device)
    outputs = model.model(
        **inputs,
        input_waypoints=input_waypoints,
        train=False,
        train_branch="fm",
        num_samples=1,
        special_token2id=model.special_token2id,
    )

    wp_pred, arrive_pred = outputs[0], outputs[1] if len(outputs) > 1 else None
    wp_pred = wp_pred.squeeze(0).detach().cpu().float().numpy()

    # `arrive` is a placeholder in the released checkpoints (no arrival head):
    # keep it as None so the metric is reported as NaN instead of a constant.
    arrive_logit = None
    if isinstance(arrive_pred, torch.Tensor) and arrive_pred.abs().sum() > 0:
        arrive_logit = float(arrive_pred.squeeze().detach().cpu().float().item())

    return wp_pred, arrive_logit
