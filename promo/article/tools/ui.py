"""Tiny UI helper for demo screenshots: launch app, maximize, capture, click, paste."""
import ctypes, os, subprocess, sys, time
ctypes.windll.shcore.SetProcessDpiAwareness(2)
import win32api, win32con, win32clipboard, win32gui, win32process
from PIL import ImageGrab

EXE = r"D:\WpfControls\SasDataDiff\target\debug\sas-data-diff.exe"
OUT = r"D:\WpfControls\SasDataDiff\promo\article\images"


def find_window(pid=None, title=None):
    found = []

    def cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        if pid is not None and win32process.GetWindowThreadProcessId(hwnd)[1] != pid:
            return
        if title is not None and title not in win32gui.GetWindowText(hwnd):
            return
        found.append(hwnd)

    win32gui.EnumWindows(cb, None)
    return found[0] if found else None


def launch():
    p = subprocess.Popen([EXE])
    hwnd = None
    for _ in range(50):
        time.sleep(0.2)
        hwnd = find_window(pid=p.pid)
        if hwnd:
            break
    if not hwnd:
        raise RuntimeError("window not found")
    win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
    win32gui.SetForegroundWindow(hwnd)
    time.sleep(1.0)
    return p, hwnd


def screenshot(name, hwnd):
    os.makedirs(OUT, exist_ok=True)
    rect = win32gui.GetWindowRect(hwnd)
    # exclude invisible resize borders
    time.sleep(0.4)
    img = ImageGrab.grab(bbox=rect, all_screens=True)
    path = os.path.join(OUT, name)
    img.save(path)
    print("shot", path, img.size)
    return img


def click(x, y, double=False):
    win32api.SetCursorPos((x, y))
    time.sleep(0.15)
    win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0)
    time.sleep(0.06)
    win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0)
    if double:
        time.sleep(0.08)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0)
        time.sleep(0.06)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0)
    time.sleep(0.3)


def set_clipboard(text):
    win32clipboard.OpenClipboard()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, text)
    finally:
        win32clipboard.CloseClipboard()


def hotkey(*keys):
    # keys: mixed strings like 'ctrl','v','enter'
    for k in keys:
        win32api.keybd_event(VK[k], 0, 0, 0)
    time.sleep(0.05)
    for k in reversed(keys):
        win32api.keybd_event(VK[k], 0, win32con.KEYEVENTF_KEYUP, 0)
    time.sleep(0.25)


VK = {
    "ctrl": win32con.VK_CONTROL, "alt": win32con.VK_MENU, "shift": win32con.VK_SHIFT,
    "enter": win32con.VK_RETURN, "tab": win32con.VK_TAB, "esc": win32con.VK_ESCAPE,
    "v": ord("V"), "a": ord("A"), "l": ord("L"),
}


def paste(text, enter=False):
    set_clipboard(text)
    hotkey("ctrl", "v")
    if enter:
        time.sleep(0.15)
        hotkey("enter")


if __name__ == "__main__":
    if sys.argv[1] == "launch":
        p, hwnd = launch()
        print("pid", p.pid, "hwnd", hwnd, "rect", win32gui.GetWindowRect(hwnd))
        screenshot("_state_initial.png", hwnd)
