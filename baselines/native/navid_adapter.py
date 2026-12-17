"""Preserve complete native NaVid text before its released action parser."""
import ast


REVISION = 'navid_complete_stop_text_v2'


def normalize_action_text(text):
    return text.strip().lower()


def released_policy_ast(tree):
    """Remove the known unconditional final-character deletion in act()."""
    pattern = ast.dump(ast.parse('self.extract_result(navigation[:-1])', mode='eval').body)
    replacements = []

    class CompleteText(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            return self.generic_visit(node) if node.name == 'act' else node

        def visit_Call(self, node):
            if ast.dump(node) == pattern:
                replacements.append(node)
                node.args = [ast.Call(func=ast.Name(id='_socialnav_normalize_action_text', ctx=ast.Load()),
                                      args=[ast.Name(id='navigation', ctx=ast.Load())], keywords=[])]
                return node
            return self.generic_visit(node)

    result = CompleteText().visit(tree)
    if len(replacements) != 1:
        raise ValueError('NaVid action parser changed: expected one extract_result(navigation[:-1]) in act')
    return result
