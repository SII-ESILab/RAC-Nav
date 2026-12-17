"""UnrealZoo keyboard action encoding shared by benchmark runtime helpers."""


class RobotActionAdapter:
    def __init__(self, config):
        self.config = config
        self.keyboard_cfg = config["keyboard_control"]

    def make_action(self, forward=0.0, turn=0.0, head=0, animation=0):
        speed = int(self.keyboard_cfg.get("movement_speed", 100))
        turn_speed = int(self.keyboard_cfg.get("turn_speed", 30))
        move = (int(turn * turn_speed), int(forward * speed))
        return (move, int(head), int(animation))

    def idle_action(self):
        return ((0, 0), 0, 0)
