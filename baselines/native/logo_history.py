"""Keep released LoGo inputs and weights exact while avoiding repeated copies."""
from __future__ import annotations

import ast
import numpy as np
import torch


def load_policy_state(model, checkpoint):
    """Map once before device transfer, copying into existing model parameters."""
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    expected = model.state_dict()
    model.load_state_dict({key: state[key] for key in expected}, strict=True)


def select_history(queue, indices):
    # Released preprocessing produces uniform float32 frames. Preserve the
    # sampled order and duplicate padding indices, without stacking all history.
    return np.array([queue[index] for index in indices])


def selected_history_ast(tree):
    """Change only the two known context gathers in the released agent method."""
    patterns = {
        ast.dump(ast.parse('np.array(self.'+name+'[i])[indices]', mode='eval').body): name
        for name in ('memory_queue', 'depth_queue')
    }
    counts = dict(memory_queue=0, depth_queue=0)

    class Gather(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            return self.generic_visit(node) if node.name == 'step_pointgoal' else node

        def visit_Subscript(self, node):
            name = patterns.get(ast.dump(node))
            if name:
                counts[name] += 1
                return ast.copy_location(ast.Call(func=ast.Name(id='_socialnav_select_history', ctx=ast.Load()),
                    args=[node.value.args[0], ast.Name(id='indices', ctx=ast.Load())], keywords=[]), node)
            return self.generic_visit(node)

    result = Gather().visit(tree)
    if counts != dict(memory_queue=1, depth_queue=1):
        raise ValueError('LoGoPlanner context history contract changed: expected one RGB and one depth '
                         'np.array(full_history)[indices] gather in step_pointgoal; '
                         'inspect the released source and update the equivalence tests before adapting it')
    return result


def released_policy_ast(tree):
    """Replace the known constructor load, then retain exact history sampling."""
    pattern = ast.dump(ast.parse(
        'self.navi_former.load_state_dict(torch.load(navi_model,map_location=self.device),strict=False)',
        mode='eval').body)
    counts = dict(constructors=0, loads=0, replacements=0)

    class SingleLoad(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            if node.name != '__init__':
                return node
            counts['constructors'] += 1
            counts['loads'] += sum(isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute) and child.func.attr == 'load'
                and isinstance(child.func.value, ast.Name) and child.func.value.id == 'torch'
                for child in ast.walk(node))
            return self.generic_visit(node)

        def visit_Expr(self, node):
            if ast.dump(node.value) == pattern:
                counts['replacements'] += 1
                return ast.copy_location(ast.Expr(value=ast.Call(
                    func=ast.Name(id='_socialnav_load_policy_state', ctx=ast.Load()),
                    args=[ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()),
                                        attr='navi_former', ctx=ast.Load()),
                          ast.Name(id='navi_model', ctx=ast.Load())], keywords=[])), node)
            return self.generic_visit(node)

    result = SingleLoad().visit(tree)
    if counts != dict(constructors=1, loads=1, replacements=1):
        raise ValueError('LoGoPlanner constructor checkpoint contract changed: expected exactly one '
                         'released torch.load(navi_model,map_location=self.device),strict=False call; '
                         'inspect the released source and update the weight-loading equivalence tests before adapting it')
    return selected_history_ast(result)
