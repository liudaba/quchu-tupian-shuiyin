"""
PyInstaller runtime hook for WatermarkEraser.

This hook runs BEFORE the main script, ensuring that os.add_dll_directory
is patched before any library (xformers, torch, etc.) can call it.

Problem: xformers._cpp_lib._register_extensions() calls os.add_dll_directory()
with the directory of __file__. In PyInstaller's onedir mode, __file__ may
point to a path that os.add_dll_directory() cannot accept (e.g., the path
may not be recognized by Windows DLL search), causing FileNotFoundError.

Solution: Monkey-patch os.add_dll_directory to catch FileNotFoundError and
return None instead, allowing xformers to gracefully degrade (skip C++ extensions).
"""
import os

_orig_add_dll_directory = getattr(os, 'add_dll_directory', None)
if _orig_add_dll_directory is not None:
    def _safe_add_dll_directory(path):
        try:
            return _orig_add_dll_directory(path)
        except (FileNotFoundError, OSError):
            return None

    os.add_dll_directory = _safe_add_dll_directory
