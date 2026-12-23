# 【中文学习注释｜服务器原文件】
# amp_tasks的Python包安装声明；pip install -e把源码注册为可导入包，修改源码后通常直接生效。
# setup.py管理包名/依赖/版本，不执行采样或PPO学习。
# 讲解按代码段组织；新增注释不参与执行。
"""Installation script for the 'trackerLab' Python package."""

from setuptools import setup

# Package metadata (hardcoded)
PACKAGE_NAME = "amp_tasks"
VERSION = "0.1.0"
AUTHOR = "zaterval"
MAINTAINER = "Tsinghua University"
MAINTAINER_EMAIL = "ziang_zheng@foxmail.com"
DESCRIPTION = "amp_tasks"
REPOSITORY = ""
KEYWORDS = ["extension", "trackerLab"]

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    # "psutil",  # NOTE: Add additional dependencies here
]

# Setup the package installation
# setup声明安装元数据与依赖；此处只补注释，本次不会运行安装。
setup(
    # Package name and metadata
    name=PACKAGE_NAME,
    version=VERSION,
    author=AUTHOR,
    maintainer=MAINTAINER,
    maintainer_email=MAINTAINER_EMAIL,
    description=DESCRIPTION,
    keywords=KEYWORDS,
    url=REPOSITORY,
    license="BSD-3-Clause",
    install_requires=INSTALL_REQUIRES,
    include_package_data=True,
    python_requires=">=3.10",
    classifiers=[
        "Natural Language :: English",
        "Programming Language :: Python :: 3.10",
    ],
    zip_safe=False,
    packages=[PACKAGE_NAME],  # Package directory
)
