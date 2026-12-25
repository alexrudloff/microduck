import json
import sys
from functools import partial
from mjlab_microduck.tasks.mdp import hop_landing
from threading import Thread
import time
from mjlab.viewer.viser.viewer import ViewerAction
from pathlib import Path
import viser
from mjlab.scripts import play
side = sys.argv[1]
foot = ("left", "right").index(side)
run = max(Path(f"logs/rsl_rl/hop_{side}").glob("*_progression"), key=lambda p:p.name)
output = Path(f"logs/watch-site/{side}.json")
output.parent.mkdir(exist_ok=True, parents=True)
checkpoint = max(run.glob("model_*.pt"), key=lambda f:int(f.stem.split("_")[1]))
server = viser.ViserServer(host="127.0.0.1", port={"left":8086,"right":8087}[side], label=f"Microduck · {side} foot")
class TrialViewer(play.ViserPlayViewer):
    def _execute_step(self):
        actor = self.policy
        if self.explore.value:
            self.policy = partial(actor, stochastic_output=True)
        try:
            ok = super()._execute_step()
        finally:
            self.policy = actor
        if ok:
            env = self.env.unwrapped
            skill = env.reward_manager.get_term_cfg("hop_skill").func
            key = self._ckpt_mgr.current_name, self.explore.value
            if key != self.last_key:
                self.last_key = key
                self.hops = self.best = self.air = self.flying = 0
                self.reset_environment()
            feet = env.scene.sensors["feet_ground_contact"].data
            airborne = round(1000 * feet.current_air_time.min().item())
            if env.episode_length_buf.item() == 0:
                self.flying = 0
            elif airborne:
                self.flying = airborne
            elif self.flying:
                self.air = self.flying
                self.flying = 0
            self.hops += int(hop_landing(env, foot).item() > 0)
            self.best = max(self.best, int(skill.chain.item()))
            if self._step_count % 10 == 0:
                data = dict(stage=skill.names[skill.stage], checkpoint=key[0][6:-3],
                            mode="On" if key[1] else "Off", air=self.air,
                            hops=self.hops, best=self.best, step=self._step_count)
                tmp = output.with_suffix(".tmp")
                tmp.write_text(json.dumps(data))
                tmp.replace(output)
        return ok

    def setup(self):
        self.last_key = None
        self.explore = self._server.gui.add_checkbox("Sample exploratory actions", initial_value=True)
        self.cfg.distance = 0.55
        self.cfg.elevation = 12
        self.cfg.azimuth = 145
        super().setup()
        self._server.gui.configure_theme(control_layout="collapsible")
        Thread(target=self.follow, daemon=True).start()

    def follow(self):
        while True:
            time.sleep(5)
            newest = max(run.glob("model_*.pt"), key=lambda f:int(f.stem.split("_")[1]))
            if newest.name != self._ckpt_mgr.current_name and time.time()-newest.stat().st_mtime > 2:
                self._actions.append((ViewerAction.FETCH_CHECKPOINT, "latest"))

play.ViserPlayViewer = partial(TrialViewer, viser_server=server)
sys.argv = ["play", f"Mjlab-Hop{side.title()}-Flat-MicroDuck", "--viewer", "viser", "--device", "cpu", "--num-envs", "1", "--checkpoint-file", str(checkpoint)]
play.main()
