# 【中文学习注释｜服务器原文件】
# 任务包入口：import amp_tasks 会递归导入子任务，执行各 __init__.py 的 gym.register。
# 任务注册只是建立名字到环境/配置的映射；gym.make 才实例化环境。
# 讲解按代码段组织；新增注释不参与执行。
"""Package containing task implementations for various robotic environments."""

import os
# import toml

# Conveniences to other module directories via relative paths
# LAB_TASKS_EXT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
# """Path to the extension source directory."""

# LAB_TASKS_METADATA = toml.load(os.path.join(LAB_TASKS_EXT_DIR, "config", "extension.toml"))
# """Extension metadata dictionary parsed from the extension.toml file."""

# Configure the module-level variables
__version__ = "0.0.1"

##
# Register Gym environments.
##

from isaaclab_tasks.utils import import_packages

# The blacklist is used to prevent importing configs from sub-packages
# 跳过 utils 包，其他任务包按 import_packages 规则导入；注册副作用使 --task 名字可被查询。
_BLACKLIST_PKGS = ["utils"]
# Import all configs in this package
import_packages(__name__, _BLACKLIST_PKGS)
