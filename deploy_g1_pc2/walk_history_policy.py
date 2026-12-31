"""Pure-NumPy 5-frame history AMP walking policy wrapper for MuJoCo Sim2Sim and G1 PC2 (Orin NX).

Exact bit-for-bit match to IsaacLab `beyondAMP-G1-29dof-WalkMultiTerrain` ObservationManager:
  - Term-major flattened CircularBuffer(history_length=5), oldest -> newest:
      [base_ang_vel*0.2 (15), projected_gravity (15), velocity_commands (15),
       joint_pos_rel (145), joint_vel_rel*0.05 (145), last_action (145)] = 480 dims.
  - Zero mocap / zero base_lin_vel / zero depth map required at deployment!
  - Uses exact same G1_CYLINDER_CFG default_pos & G1_ACTION_SCALE as v6.0 Punch for seamless switching.
"""
from collections import deque
import numpy as np


class WalkHistoryPolicy:
    def __init__(self, npz_path: str, hg_names: list[str], default_pos_fn, joint_params_fn, omega: float):
        p = np.load(npz_path, allow_pickle=True)
        self.layers = [(p[f"w{i}"], p[f"b{i}"]) for i in range(4)]
        self.pol_names = [str(n) for n in p["joint_names"]]
        self.history_len = int(p["history_len"]) if "history_len" in p.files else 5
        self.pol_to_hg = np.array([hg_names.index(n) for n in self.pol_names], dtype=np.int32)
        self.q_def_pol = np.array([default_pos_fn(n) for n in self.pol_names], dtype=np.float64)
        self.scale_pol = np.array(
            [0.25 * joint_params_fn(n)[1] / (joint_params_fn(n)[0] * omega ** 2) for n in self.pol_names],
            dtype=np.float64,
        )
        self._bufs = None
        self.last_action_pol = np.zeros(len(self.pol_names), dtype=np.float64)

    def reset(self):
        self._bufs = None
        self.last_action_pol = np.zeros(len(self.pol_names), dtype=np.float64)

    def _push_terms(self, terms: list[np.ndarray]) -> np.ndarray:
        if self._bufs is None:
            # Matches IsaacLab CircularBuffer first-step backfill (repeats initial frame history_len times)
            self._bufs = [deque([t.copy() for _ in range(self.history_len)], maxlen=self.history_len) for t in terms]
        else:
            for buf, t in zip(self._bufs, terms):
                buf.append(t.copy())
        return np.concatenate([np.concatenate(list(buf)) for buf in self._bufs], axis=0)

    def step(self, wb: np.ndarray, pg: np.ndarray, vel_cmd: np.ndarray, q_hg: np.ndarray, dq_hg: np.ndarray) -> np.ndarray:
        """Compute 29-dim target joint positions in policy order (and store last_action)."""
        q_pol = q_hg[self.pol_to_hg]
        dq_pol = dq_hg[self.pol_to_hg]
        terms = [
            np.clip(wb * 0.2, -100.0, 100.0),
            pg,
            np.asarray(vel_cmd, dtype=np.float64),
            np.clip(q_pol - self.q_def_pol, -100.0, 100.0),
            np.clip(dq_pol * 0.05, -100.0, 100.0),
            np.clip(self.last_action_pol, -12.0, 12.0),
        ]
        obs = self._push_terms(terms)
        h = obs
        for i, (w, b) in enumerate(self.layers):
            h = w @ h + b
            if i < len(self.layers) - 1:
                h = np.where(h > 0.0, h, np.expm1(np.minimum(h, 0.0)))
        self.last_action_pol = h
        return self.q_def_pol + self.scale_pol * h
