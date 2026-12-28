"""
在桌面创建 WatermarkEraser 快捷方式
使用自定义 LOGO 图标

使用方法：
  1. 将你的 LOGO 图片（.ico 格式）放到本脚本同目录下，命名为 图片处理.ico
  2. 双击运行本脚本，即可在桌面创建快捷方式

如果没有 图片处理.ico，快捷方式将使用默认的 Python 图标。
"""

import os
import sys

# ── 配置 ──
APP_NAME = "WatermarkEraser"          # 快捷方式名称
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ICON_NAME = "图片处理.ico"             # 图标文件名
ICON_PATH = os.path.join(SCRIPT_DIR, ICON_NAME)

# 优先使用打包后的 exe，其次使用 launcher.py
EXE_PATH = os.path.join(SCRIPT_DIR, "dist", "WatermarkEraser", "WatermarkEraser.exe")
LAUNCHER_PATH = os.path.join(SCRIPT_DIR, "launcher.py")


def get_target_path():
    """获取启动目标路径"""
    if os.path.isfile(EXE_PATH):
        return EXE_PATH
    if os.path.isfile(LAUNCHER_PATH):
        return LAUNCHER_PATH
    print("[错误] 找不到可执行文件:")
    print(f"  未找到: {EXE_PATH}")
    print(f"  未找到: {LAUNCHER_PATH}")
    return None


def get_icon_path():
    """获取图标路径"""
    if os.path.isfile(ICON_PATH):
        return ICON_PATH
    # 检查 dist 目录下是否有 ico
    dist_icon = os.path.join(SCRIPT_DIR, "dist", "WatermarkEraser", ICON_NAME)
    if os.path.isfile(dist_icon):
        return dist_icon
    return ""


def create_shortcut():
    """创建桌面快捷方式"""
    target = get_target_path()
    if target is None:
        return False

    icon = get_icon_path()

    # 获取桌面路径
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders") as key:
            desktop, _ = winreg.QueryValueEx(key, "Desktop")
    except Exception:
        desktop = os.path.join(os.path.expanduser("~"), "Desktop")

    shortcut_path = os.path.join(desktop, f"{APP_NAME}.lnk")

    # 使用 Windows Shell 创建快捷方式
    try:
        import pythoncom
        from win32com.shell import shell, shellcon
    except ImportError:
        # 回退：使用 PowerShell 创建
        return create_shortcut_powershell(target, icon, shortcut_path)

    try:
        shortcut = pythoncom.CoCreateInstance(
            shell.CLSID_ShellLink,
            None,
            pythoncom.CLSCTX_INPROC_SERVER,
            shell.IID_IShellLink
        )
        shortcut.SetPath(target)
        shortcut.SetWorkingDirectory(SCRIPT_DIR)
        shortcut.SetDescription(f"{APP_NAME} - AI 水印消除工具")
        if icon:
            shortcut.SetIconLocation(icon, 0)

        persist = shortcut.QueryInterface(pythoncom.IID_IPersistFile)
        persist.Save(shortcut_path, 0)

        print(f"[成功] 快捷方式已创建: {shortcut_path}")
        if icon:
            print(f"[图标] 使用自定义图标: {icon}")
        else:
            print(f"[提示] 未找到 {ICON_NAME}，使用默认图标")
            print(f"       请将 .ico 图标放到: {SCRIPT_DIR}\\{ICON_NAME}")
        return True
    except Exception as e:
        print(f"[错误] 创建快捷方式失败: {e}")
        return False


def create_shortcut_powershell(target, icon, shortcut_path):
    """使用 PowerShell 创建快捷方式（无需 pywin32）"""
    try:
        # 转义 PowerShell 特殊字符
        target_ps = target.replace("'", "''")
        shortcut_ps = shortcut_path.replace("'", "''")
        workdir_ps = SCRIPT_DIR.replace("'", "''")

        ps_script = f"""
$ws = New-Object -ComObject WScript.Shell
$sc = $ws.CreateShortcut('{shortcut_ps}')
$sc.TargetPath = '{target_ps}'
$sc.WorkingDirectory = '{workdir_ps}'
$sc.Description = '{APP_NAME} - AI 水印消除工具'
"""
        if icon:
            icon_ps = icon.replace("'", "''")
            ps_script += f"$sc.IconLocation = '{icon_ps}, 0'\n"

        ps_script += "$sc.Save()\n"

        import subprocess
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True, text=True, timeout=10
        )

        if result.returncode == 0:
            print(f"[成功] 快捷方式已创建: {shortcut_path}")
            if icon:
                print(f"[图标] 使用自定义图标: {icon}")
            else:
                print(f"[提示] 未找到 {ICON_NAME}，使用默认图标")
                print(f"       请将 .ico 图标放到: {SCRIPT_DIR}\\{ICON_NAME}")
            return True
        else:
            print(f"[错误] PowerShell 创建失败: {result.stderr.strip()}")
            return False
    except Exception as e:
        print(f"[错误] PowerShell 方式创建失败: {e}")
        return False


def main():
    print("=" * 50)
    print(f"  {APP_NAME} 桌面快捷方式创建工具")
    print("=" * 50)
    print()

    target = get_target_path()
    if target:
        print(f"[目标] {target}")
    else:
        input("\n按回车键退出...")
        sys.exit(1)

    icon = get_icon_path()
    if icon:
        print(f"[图标] {icon}")
    else:
        print(f"[图标] 未找到自定义图标 ({ICON_NAME})")

    print()

    if create_shortcut():
        print("\n完成！双击桌面快捷方式即可启动程序。")
    else:
        print("\n创建失败，请尝试手动创建快捷方式。")

    input("\n按回车键退出...")


if __name__ == "__main__":
    main()
