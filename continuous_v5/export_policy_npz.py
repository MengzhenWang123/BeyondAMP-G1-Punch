"""Export a continuous_v5 checkpoint's actor MLP to a torch-free .npz for MuJoCo Sim2Sim.

Usage: python export_policy_npz.py <model.pt> <eval_npz_with_joint_names> <out.npz>
The joint order is taken from the Isaac Lab eval trajectory (robot.joint_names), which is
exactly the order of the 29 policy action/observation joints.
"""
import sys
import numpy as np
import torch

# Add rsl_rl_amp so pickle can deserialize amp_normalizer in checkpoint
sys.path.insert(0, r"C:\Users\86133\.gemini\antigravity\brain\2e444204-c4d4-4c25-b69b-c02b4276e595\scratch\gh_repo\source\rsl_rl_amp")

ckpt_path, ref_npz, out_path = sys.argv[1:4]
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
sd = ck["model_state_dict"]
actor_keys = sorted(k for k in sd if k.startswith("actor.") and k.endswith("weight"))
print("actor weight keys:", actor_keys, flush=True)
out = {}
for i, k in enumerate(actor_keys):
    out[f"w{i}"] = sd[k].numpy().astype(np.float64)
    out[f"b{i}"] = sd[k.replace("weight", "bias")].numpy().astype(np.float64)
    print(k, tuple(sd[k].shape), flush=True)
assert out["w0"].shape[1] == 105 and out[f"w{len(actor_keys)-1}"].shape[0] == 29
names = [str(x) for x in np.load(ref_npz, allow_pickle=True)["joint_names"]]
assert len(names) == 29
out["joint_names"] = np.array(names)
np.savez(out_path, **out)
print("EXPORTED", out_path, "layers=", len(actor_keys), flush=True)
