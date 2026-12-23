# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# 【中文学习注释｜服务器原文件】
# 将已训练actor导出为JIT/ONNX，供推理部署；不是继续训练或导出完整仿真环境。
# 这里copy.deepcopy确实复制网络和权重，区别于AMPPPO里self.actor_critic=actor_critic只共享引用。
# 讲解按代码段组织；新增注释不参与执行。
import copy
import os
import torch


# 【函数总览 export_policy_as_jit】输入策略/可选观测归一化器/输出目录，生成JIT文件。
def export_policy_as_jit(policy: object, normalizer: object | None, path: str, filename="policy.pt"):
    """Export policy into a Torch JIT file.

    Args:
        policy: The policy torch module.
        normalizer: The empirical normalizer module. If None, Identity is used.
        path: The path to the saving directory.
        filename: The name of exported JIT file. Defaults to "policy.pt".
    """
    # 【JIT导出入口】创建独立导出模块再保存，不改变原训练网络。
    policy_exporter = _TorchPolicyExporter(policy, normalizer)
    policy_exporter.export(path, filename)


# 【函数总览 export_policy_as_onnx】生成ONNX文件，可选打印导出信息。
def export_policy_as_onnx(
    policy: object, path: str, normalizer: object | None = None, filename="policy.onnx", verbose=False
):
    """Export policy into a Torch ONNX file.

    Args:
        policy: The policy torch module.
        normalizer: The empirical normalizer module. If None, Identity is used.
        path: The path to the saving directory.
        filename: The name of exported ONNX file. Defaults to "policy.onnx".
        verbose: Whether to print the model summary. Defaults to False.
    """
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
    # 【ONNX导出入口】创建对应包装器，准备样例输入后导出计算图。
    policy_exporter = _OnnxPolicyExporter(policy, normalizer, verbose)
    policy_exporter.export(path, filename)


"""
Helper Classes - Private.
"""


# 【类总览 _TorchPolicyExporter】JIT推理包装模块，RNN状态内置为buffer。
class _TorchPolicyExporter(torch.nn.Module):
    """Exporter of actor-critic into JIT file."""

    # 【函数总览 _TorchPolicyExporter.__init__】复制actor/可选循环层和观测归一化器，设置导出接口。
    def __init__(self, policy, normalizer=None):
        super().__init__()
        self.is_recurrent = policy.is_recurrent
        # copy policy parameters
        if hasattr(policy, "actor"):
            # deepcopy创建独立actor副本，参数数字相同但存储独立；后面转CPU不会搬动原训练网络。
            self.actor = copy.deepcopy(policy.actor)
            if self.is_recurrent:
                self.rnn = copy.deepcopy(policy.memory_a.rnn)
        elif hasattr(policy, "student"):
            self.actor = copy.deepcopy(policy.student)
            if self.is_recurrent:
                self.rnn = copy.deepcopy(policy.memory_s.rnn)
        else:
            raise ValueError("Policy does not have an actor/student module.")
        # set up recurrent network
        if self.is_recurrent:
            self.rnn.cpu()
            self.rnn_type = type(self.rnn).__name__.lower()  # 'lstm' or 'gru'
            # register_buffer保存推理时的隐藏状态；它不是可学习Parameter，但能随模块保存/移动。
            self.register_buffer("hidden_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size))
            if self.rnn_type == "lstm":
                self.register_buffer("cell_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size))
                # 按循环层类型替换forward和reset，保证部署调用带正确的记忆逻辑。
                self.forward = self.forward_lstm
                self.reset = self.reset_memory
            elif self.rnn_type == "gru":
                self.forward = self.forward_gru
                self.reset = self.reset_memory
            else:
                raise NotImplementedError(f"Unsupported RNN type: {self.rnn_type}")
        # copy normalizer if exists
        if normalizer:
            # 复制actor观测normalizer；没有则Identity原样通过。不要误用判别器的AMP特征归一化器。
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = torch.nn.Identity()

    # 【函数总览 _TorchPolicyExporter.forward_lstm】执行一个LSTM推理步；JIT存状态，ONNX显式返回状态。
    def forward_lstm(self, x):
        x = self.normalizer(x)
        # 增加单步时间维，LSTM读(h,c)，返回新状态并原地存入buffer。
        x, (h, c) = self.rnn(x.unsqueeze(0), (self.hidden_state, self.cell_state))
        self.hidden_state[:] = h
        self.cell_state[:] = c
        x = x.squeeze(0)
        return self.actor(x)

    # 【函数总览 _TorchPolicyExporter.forward_gru】执行一个GRU推理步，状态处理方式取决于导出格式。
    def forward_gru(self, x):
        x = self.normalizer(x)
        # GRU只有一个隐藏状态h，其他流程相同。
        x, h = self.rnn(x.unsqueeze(0), self.hidden_state)
        self.hidden_state[:] = h
        x = x.squeeze(0)
        return self.actor(x)

    # 【函数总览 _TorchPolicyExporter.forward】前馈策略：归一化观测后输出actor动作。
    def forward(self, x):
        # 前馈路径：观测归一化→actor均值动作，没有探索采样。
        return self.actor(self.normalizer(x))

    # 【函数总览 _TorchPolicyExporter.reset】前馈版无需跨步记忆；RNN会替换为reset_memory。
    @torch.jit.export
    def reset(self):
        pass

    # 【函数总览 _TorchPolicyExporter.reset_memory】清空导出模型的隐藏状态/单元状态。
    def reset_memory(self):
        # 新回合/新任务时清导出模型隐藏记忆，防止前一个回合影响新动作。
        self.hidden_state[:] = 0.0
        if hasattr(self, "cell_state"):
            self.cell_state[:] = 0.0

    # 【函数总览 _TorchPolicyExporter.export】将副本转CPU，JIT编译后保存。
    def export(self, path, filename):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, filename)
        self.to("cpu")
        # torch.jit.script编译包装模块后save；保存的是部署推理计算，不含Adam更新循环。
        traced_script_module = torch.jit.script(self)
        traced_script_module.save(path)


# 【类总览 _OnnxPolicyExporter】ONNX包装模块，RNN状态显式进出。
class _OnnxPolicyExporter(torch.nn.Module):
    """Exporter of actor-critic into ONNX file."""

    # 【函数总览 _OnnxPolicyExporter.__init__】复制actor/可选循环层和观测归一化器，设置导出接口。
    def __init__(self, policy, normalizer=None, verbose=False):
        super().__init__()
        self.verbose = verbose
        self.is_recurrent = policy.is_recurrent
        # copy policy parameters
        if hasattr(policy, "actor"):
            # ONNX包装器也复制actor；RNN的隐藏状态在ONNX中改为显式输入/输出。
            self.actor = copy.deepcopy(policy.actor)
            if self.is_recurrent:
                self.rnn = copy.deepcopy(policy.memory_a.rnn)
        elif hasattr(policy, "student"):
            self.actor = copy.deepcopy(policy.student)
            if self.is_recurrent:
                self.rnn = copy.deepcopy(policy.memory_s.rnn)
        else:
            raise ValueError("Policy does not have an actor/student module.")
        # set up recurrent network
        if self.is_recurrent:
            self.rnn.cpu()
            self.rnn_type = type(self.rnn).__name__.lower()  # 'lstm' or 'gru'
            if self.rnn_type == "lstm":
                self.forward = self.forward_lstm
            elif self.rnn_type == "gru":
                self.forward = self.forward_gru
            else:
                raise NotImplementedError(f"Unsupported RNN type: {self.rnn_type}")
        # copy normalizer if exists
        if normalizer:
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = torch.nn.Identity()

    # 【函数总览 _OnnxPolicyExporter.forward_lstm】执行一个LSTM推理步；JIT存状态，ONNX显式返回状态。
    def forward_lstm(self, x_in, h_in, c_in):
        x_in = self.normalizer(x_in)
        # LSTM输入obs,h,c，输出动作,h新,c新；部署调用者保存状态并在下一步传回。
        x, (h, c) = self.rnn(x_in.unsqueeze(0), (h_in, c_in))
        x = x.squeeze(0)
        return self.actor(x), h, c

    # 【函数总览 _OnnxPolicyExporter.forward_gru】执行一个GRU推理步，状态处理方式取决于导出格式。
    def forward_gru(self, x_in, h_in):
        x_in = self.normalizer(x_in)
        # GRU输入obs,h，输出动作,h新。
        x, h = self.rnn(x_in.unsqueeze(0), h_in)
        x = x.squeeze(0)
        return self.actor(x), h

    # 【函数总览 _OnnxPolicyExporter.forward】前馈策略：归一化观测后输出actor动作。
    def forward(self, x):
        return self.actor(self.normalizer(x))

    # 【函数总览 _OnnxPolicyExporter.export】准备符合网络维数的样例输入，导出带参数的ONNX图。
    def export(self, path, filename):
        self.to("cpu")
        self.eval()
        if self.is_recurrent:
            # 零数组用于说明输入形状，不是拿全零观测训练网络。
            obs = torch.zeros(1, self.rnn.input_size)
            h_in = torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)

            if self.rnn_type == "lstm":
                c_in = torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
                # 导出包括参数、算子版本、输入输出名字；dynamic_axes={}表示此处未声明动态轴。
                torch.onnx.export(
                    self,
                    (obs, h_in, c_in),
                    os.path.join(path, filename),
                    export_params=True,
                    opset_version=11,
                    verbose=self.verbose,
                    input_names=["obs", "h_in", "c_in"],
                    output_names=["actions", "h_out", "c_out"],
                    dynamic_axes={},
                )
            elif self.rnn_type == "gru":
                torch.onnx.export(
                    self,
                    (obs, h_in),
                    os.path.join(path, filename),
                    export_params=True,
                    opset_version=11,
                    verbose=self.verbose,
                    input_names=["obs", "h_in"],
                    output_names=["actions", "h_out"],
                    dynamic_axes={},
                )
            else:
                raise NotImplementedError(f"Unsupported RNN type: {self.rnn_type}")
        else:
            # 前馈样例固定batch=1且观测维数取actor第一层输入；部署端需匹配该输入规格。
            obs = torch.zeros(1, self.actor[0].in_features)
            torch.onnx.export(
                self,
                obs,
                os.path.join(path, filename),
                export_params=True,
                opset_version=11,
                verbose=self.verbose,
                input_names=["obs"],
                output_names=["actions"],
                dynamic_axes={},
            )
