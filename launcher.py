"""
WatermarkEraser 启动器
- 检测 Python 环境
- 自动检查并安装依赖
- 启动主程序（使用 pythonw 避免控制台窗口）
"""

import sys
import os
import subprocess
import importlib

# 当前脚本所在目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_SCRIPT = os.path.join(SCRIPT_DIR, "watermark_eraser.py")

# 依赖列表：(包名, 导入名)
DEPENDENCIES = [
    ("PySide6", "PySide6"),
    ("opencv-python", "cv2"),
    ("numpy", "numpy"),
    ("onnxruntime", "onnxruntime"),
]


def check_python_version():
    """检查 Python 版本是否满足要求"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print(f"[错误] 需要 Python 3.9 或更高版本，当前版本: {sys.version}")
        return False
    print(f"[信息] Python 版本: {sys.version.split()[0]}")
    return True


def is_package_installed(import_name):
    """检查包是否已安装"""
    try:
        importlib.import_module(import_name)
        return True
    except ImportError:
        return False


def install_package(package_name):
    """安装指定的包"""
    print(f"[安装] 正在安装 {package_name} ...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", package_name],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode == 0:
            print(f"[完成] {package_name} 安装成功")
            return True
        else:
            print(f"[错误] {package_name} 安装失败:")
            print(result.stderr.strip())
            return False
    except subprocess.TimeoutExpired:
        print(f"[错误] {package_name} 安装超时")
        return False
    except Exception as e:
        print(f"[错误] {package_name} 安装异常: {e}")
        return False


def check_and_install_dependencies():
    """检查并安装所有依赖"""
    missing = []
    for pkg_name, import_name in DEPENDENCIES:
        if not is_package_installed(import_name):
            missing.append(pkg_name)
            print(f"[缺失] {pkg_name} (import {import_name})")
        else:
            print(f"[就绪] {pkg_name}")

    if not missing:
        print("[信息] 所有依赖已就绪")
        return True

    print(f"\n[信息] 需要安装 {len(missing)} 个依赖包: {', '.join(missing)}")
    print("[信息] 正在自动安装...\n")

    failed = []
    for pkg_name in missing:
        if not install_package(pkg_name):
            failed.append(pkg_name)

    if failed:
        print(f"\n[错误] 以下依赖安装失败: {', '.join(failed)}")
        print("[提示] 请尝试手动安装: pip install " + " ".join(failed))
        return False

    print("\n[信息] 所有依赖安装完成")
    return True


def _get_pythonw_path():
    """获取 pythonw.exe 路径"""
    python_dir = os.path.dirname(sys.executable)
    pythonw = os.path.join(python_dir, "pythonw.exe")
    if os.path.isfile(pythonw):
        return pythonw
    return None


def launch_main_app():
    """启动主程序"""
    if not os.path.isfile(MAIN_SCRIPT):
        print(f"[错误] 找不到主程序: {MAIN_SCRIPT}")
        return False

    print(f"\n[启动] 正在启动 WatermarkEraser ...\n")

    # 优先使用 pythonw.exe 启动，避免控制台窗口
    pythonw = _get_pythonw_path()

    try:
        if pythonw:
            # pythonw 模式：分离进程，无控制台窗口
            DETACHED_PROCESS = 0x00000008
            subprocess.Popen(
                [pythonw, MAIN_SCRIPT],
                cwd=SCRIPT_DIR,
                creationflags=DETACHED_PROCESS,
            )
            print("[信息] 主程序已启动（无控制台模式）")
        else:
            # 回退到 python.exe：分离进程
            DETACHED_PROCESS = 0x00000008
            subprocess.Popen(
                [sys.executable, MAIN_SCRIPT],
                cwd=SCRIPT_DIR,
                creationflags=DETACHED_PROCESS,
            )
            print("[信息] 主程序已启动（控制台模式）")
        return True
    except Exception as e:
        print(f"[错误] 主程序启动异常: {e}")
        return False


def main():
    print("=" * 50)
    print("  WatermarkEraser 启动器")
    print("=" * 50)
    print()

    # 1. 检查 Python 版本
    if not check_python_version():
        input("\n按回车键退出...")
        sys.exit(1)

    print()

    # 2. 检查并安装依赖
    if not check_and_install_dependencies():
        input("\n按回车键退出...")
        sys.exit(1)

    print()

    # 3. 启动主程序
    if not launch_main_app():
        input("\n按回车键退出...")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"\n[致命错误] {e}")
        traceback.print_exc()
        input("\n按回车键退出...")
