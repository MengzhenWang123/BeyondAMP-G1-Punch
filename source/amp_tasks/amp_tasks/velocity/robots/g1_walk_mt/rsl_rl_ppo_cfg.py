from isaaclab.utils import configclass
from beyondAMP.isaaclab.rsl_rl.configs.rl_cfg import RslRlPpoActorCriticCfg
from beyondAMP.isaaclab.rsl_rl.configs.amp_cfg import (
    MotionDatasetCfg,
    AMPPPOWeightedAlgorithmCfg,
    AMPRunnerCfg,
)
from beyondAMP.obs_groups import AMPObsBaiscTerms
from robotlib.robot_keys.g1_29d import g1_key_body_names, g1_anchor_name

FILE_WALK_CLEAN = "data/demo/walk/walk1_subject1_clean_50fps.npz"


@configclass
class G1WalkMultiTerrainAMPRunnerCfg(AMPRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 250
    experiment_name = "g1_walk_mt"
    run_name = "amp_soft_mt"
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = AMPPPOWeightedAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        rescore_interval=100,
    )
    amp_data = MotionDatasetCfg(
        motion_files=[FILE_WALK_CLEAN],
        body_names=g1_key_body_names,
        amp_obs_terms=AMPObsBaiscTerms,
        anchor_name=g1_anchor_name,
    )
    amp_discr_hidden_dims = [256, 256]
    amp_reward_coef = 0.025
    amp_task_reward_lerp = 0.5  # 60% task (velocity + terrain clearance) / 40% AMP human walking style
