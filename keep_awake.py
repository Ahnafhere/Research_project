"""Keep Windows awake until a given process exits (no power settings are changed).

Usage:  python keep_awake.py <pid-to-wait-for>
Uses SetThreadExecutionState, which only lasts while this script runs.
"""
import ctypes
import sys

ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
SYNCHRONIZE, INFINITE = 0x00100000, 0xFFFFFFFF

kernel32 = ctypes.windll.kernel32
pid = int(sys.argv[1])
handle = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
if not handle:
    sys.exit(f"process {pid} not found")
kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
print(f"keeping the PC awake until process {pid} exits", flush=True)
kernel32.WaitForSingleObject(handle, INFINITE)
kernel32.SetThreadExecutionState(ES_CONTINUOUS)
print("done: normal sleep settings apply again", flush=True)
