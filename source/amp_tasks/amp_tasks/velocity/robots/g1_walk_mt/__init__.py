import gymnasium as gym

gym.register(
    id="beyondAMP-G1-29dof-WalkMultiTerrain",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.walk_mt_env_cfg:G1WalkMultiTerrainAMPEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.rsl_rl_ppo_cfg:G1WalkMultiTerrainAMPRunnerCfg",
    },
)
