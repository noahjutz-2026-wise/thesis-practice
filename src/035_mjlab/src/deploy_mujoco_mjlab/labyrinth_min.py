from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from mjlab.actuator.xml_actuator import XmlActuatorCfg
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import observations as obs_fns
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointEffortActionCfg
from mjlab.envs.mdp.events import reset_scene_to_default, resolve_env_ids
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene.scene import SceneCfg
from mjlab.sim import SimulationCfg
from mjlab.terrains.terrain_entity import TerrainEntityCfg
from mjlab.utils.lab_api.math import subtract_frame_transforms

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer

LABYRINTH_XML = Path(__file__).parents[3] / "704_backend_mujoco/export.xml"


def _ball_wrt_board(env) -> torch.Tensor:
    board: Entity = env.scene["board"]
    bi = board.body_names.index("board")
    ball: Entity = env.scene["ball"]
    ball_pos, _ = subtract_frame_transforms(
        board.data.body_link_pos_w[:, bi],
        board.data.body_link_quat_w[:, bi],
        ball.data.root_link_pos_w,
    )
    return ball_pos


def _target_xy(env) -> torch.Tensor:
    if not hasattr(env, "target_xy"):
        env.target_xy = torch.zeros((env.num_envs, 2), device=env.device)
    return env.target_xy


def _dist_to_target(env) -> torch.Tensor:
    return torch.linalg.norm(_ball_wrt_board(env)[:, :2] - _target_xy(env), dim=-1)


def ball_xy(env) -> torch.Tensor:
    return _ball_wrt_board(env)[:, :2]


def target_xy(env) -> torch.Tensor:
    return _target_xy(env)


def dir_to_target(env) -> torch.Tensor:
    delta = _target_xy(env) - ball_xy(env)
    return delta / delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def distance_reward(env) -> torch.Tensor:
    return -torch.clamp(_dist_to_target(env), 0.0, 1.0)


def ball_fallen(env) -> torch.Tensor:
    return _ball_wrt_board(env)[:, 2] < -0.1


def reset_episode(env, env_ids) -> None:
    env_ids = resolve_env_ids(env, env_ids)
    reset_scene_to_default(env, env_ids)

    ball: Entity = env.scene["ball"]
    root_state = ball.data.default_root_state[env_ids].clone()
    root_state[:, 0:2] = torch.rand((len(env_ids), 2), device=env.device) * 1.8 - 0.9
    root_state[:, 0:3] += env.scene.env_origins[env_ids]
    ball.write_root_state_to_sim(root_state, env_ids=env_ids)

    _target_xy(env)[env_ids] = (
        torch.rand((len(env_ids), 2), device=env.device) * 1.8 - 0.9
    )


class TargetMarkerCommand(CommandTerm):
    @property
    def command(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 3, device=self.device)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        pass

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        pass

    def _update_metrics(self) -> None:
        pass

    def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
        targets = _target_xy(self._env).cpu().numpy()
        origins = self._env.scene.env_origins.cpu().numpy()
        for e in visualizer.get_env_indices(self.num_envs):
            center = origins[e] + np.array([targets[e][0], targets[e][1], 1.05])
            visualizer.add_box(
                center=center,
                size=np.array([0.02, 0.02, 0.02]),
                mat=np.eye(3),
                color=(0, 1, 0, 1),
            )


class TargetMarkerCommandCfg(CommandTermCfg):
    def build(self, env: "ManagerBasedRlEnv") -> TargetMarkerCommand:
        return TargetMarkerCommand(self, env)


class AtTargetTermination(ManagerTermBase):
    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        self.timer = torch.zeros((self.num_envs,), device=self.device)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.timer[env_ids] = 0.0

    def __call__(self, env) -> torch.Tensor:
        at_target = _dist_to_target(env) < 0.001
        self.timer = torch.where(at_target, self.timer + self._env.step_dt, 0.0)
        return self.timer >= 10.0


def _get_board_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(LABYRINTH_XML))
    spec.delete(spec.body("ball"))
    for sensor in list(spec.sensors):
        if "ball" in sensor.name:
            spec.delete(sensor)
    return spec


def _get_ball_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(LABYRINTH_XML))
    spec.delete(spec.body("board"))
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    return spec


def _get_scene_cfg() -> SceneCfg:
    return SceneCfg(
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={
            "ball": EntityCfg(
                spec_fn=_get_ball_spec,
                init_state=EntityCfg.InitialStateCfg(pos=(0.01, 0.1, 1.03)),
            ),
            "board": EntityCfg(
                spec_fn=_get_board_spec,
                init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
                articulation=EntityArticulationInfoCfg(
                    actuators=(
                        XmlActuatorCfg(target_names_expr=("joint_x", "joint_y")),
                    )
                ),
            ),
        },
        num_envs=2,
    )


def labyrinth_min_env_cfg() -> ManagerBasedRlEnvCfg:
    terms = {
        "ball_xy": ObservationTermCfg(func=ball_xy),
        "target_xy": ObservationTermCfg(func=target_xy),
        "dir_to_target": ObservationTermCfg(func=dir_to_target),
        "last_action": ObservationTermCfg(func=obs_fns.last_action),
    }
    observations = {
        "actor": ObservationGroupCfg(terms),
        "critic": ObservationGroupCfg(terms),
    }
    events = {"reset": EventTermCfg(mode="reset", func=reset_episode)}
    actions = {
        "effort": JointPositionActionCfg(
            entity_name="board",
            actuator_names=("joint_x", "joint_y"),
            clip={".*": (-1.0, 1.0)},
        )
    }
    terminations = {
        "fallen": TerminationTermCfg(func=ball_fallen),
        "at_target": TerminationTermCfg(func=AtTargetTermination),
    }
    rewards = {
        "distance": RewardTermCfg(func=distance_reward, weight=1.0),
        "fallen": RewardTermCfg(func=ball_fallen, weight=-100.0),
    }

    sim = SimulationCfg(njmax=120)
    commands: dict[str, CommandTermCfg] = {
        "target_marker": TargetMarkerCommandCfg(
            debug_vis=True, resampling_time_range=(1e9, 1e9)
        )
    }
    return ManagerBasedRlEnvCfg(
        sim=sim,
        scene=_get_scene_cfg(),
        decimation=5,
        commands=commands,
        events=events,
        actions=actions,
        terminations=terminations,
        rewards=rewards,
        observations=observations,
        episode_length_s=30,
    )
