"""使用 beyondamp 解释器和服务器已有依赖；只改变本进程的搜索路径。

依赖：Isaac Sim 提供 NumPy，sim51 提供当前缺失的 PyTorch 及其依赖。
这不是独立环境迁移方案；移动/修改上述两个目录后需要重新验证。
"""
import importlib
from pathlib import Path
import runpy
import site
import sys

if len(sys.argv) < 2:
    raise SystemExit('Usage: run_verified.sh scripts/factoryIsaac/evaluate_punch.py [arguments]')

# append/addsitedir 保留 beyondamp 已安装包的优先级；禁用 ~/.local 由 shell 入口完成。
site.addsitedir('/home/isaac/isaacsim/kit/python/lib/python3.11/site-packages')
sys.path.append('/home/xiaoji/miniconda3/envs/sim51/lib/python3.11/site-packages')
print('[RUNTIME] executable:', sys.executable, flush=True)
for name in ('numpy', 'torch', 'gymnasium'):
    module = importlib.import_module(name)
    print('[RUNTIME]', name, module.__version__, module.__file__, flush=True)

script = Path(sys.argv[1]).resolve(strict=True)
sys.argv = [str(script), *sys.argv[2:]]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name='__main__')
