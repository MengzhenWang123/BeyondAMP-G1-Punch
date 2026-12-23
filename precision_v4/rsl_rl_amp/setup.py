# 【中文学习注释｜服务器原文件】
# rsl_rl_amp的Python包安装声明；pip install -e把源码注册为可导入包，修改源码后通常直接生效。
# setup.py管理包名/依赖/版本，不执行采样或PPO学习。
# 讲解按代码段组织；新增注释不参与执行。
from setuptools import find_packages
from setuptools import setup

# setup声明安装元数据与依赖；此处只补注释，本次不会运行安装。
setup(name='rsl_rl_amp',
      version='1.0.2',
      author='Nikita Rudin',
      author_email='rudinn@ethz.ch',
      license="BSD-3-Clause",
      packages=find_packages(),
      description='Fast and simple RL algorithms implemented in pytorch',
      python_requires='>=3.6',
      install_requires=[
            "torch>=1.4.0",
            "torchvision>=0.5.0",
            "numpy>=1.16.4"],
)
