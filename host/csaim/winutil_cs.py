"""Localizacao da janela do jogo por substring do titulo (Win32, via ctypes).

O `tracker.winutil` acha a janela por titulo exato (`FindWindowW`). O Xash3D
FWGS abre com titulos que variam ("Xash3D FWGS", nome do jogo/host), entao aqui
usamos `EnumWindows` para casar por pedaco do titulo e obter o retangulo da area
cliente em coordenadas de tela.
"""
import sys

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _user32 = ctypes.windll.user32
    _WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def set_dpi_aware():
        """Sem isso, com escala de tela != 100%, as coordenadas nao batem com os pixels capturados."""
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            _user32.SetProcessDPIAware()

    def window_client_rect(title):
        """(left, top, width, height) da area cliente pela janela de titulo exato; None se nao achar."""
        hwnd = _user32.FindWindowW(None, title)
        if not hwnd:
            return None
        return client_rect(hwnd)

    def list_windows():
        """[(hwnd, titulo)] de todas as janelas visiveis com titulo."""
        out = []

        def _cb(hwnd, _lparam):
            if not _user32.IsWindowVisible(hwnd):
                return True
            n = _user32.GetWindowTextLengthW(hwnd)
            if n > 0:
                buf = ctypes.create_unicode_buffer(n + 1)
                _user32.GetWindowTextW(hwnd, buf, n + 1)
                if buf.value:
                    out.append((hwnd, buf.value))
            return True

        _user32.EnumWindows(_WNDENUMPROC(_cb), 0)
        return out

    def find_window_substring(sub):
        """(hwnd, titulo) da melhor janela cujo titulo contem `sub` (sem caixa); None."""
        s = sub.lower()
        matches = [(hwnd, title) for hwnd, title in list_windows() if s in title.lower()]
        if not matches:
            return None
        # Prefere titulos que comecam com `sub` (ex.: "Xash3D FWGS") em vez de abas/terminais
        matches.sort(key=lambda item: (0 if item[1].lower().startswith(s) else 1, len(item[1])))
        return matches[0]

    def is_foreground(hwnd):
        """True se `hwnd` for a janela ativa em primeiro plano."""
        return bool(hwnd and _user32.GetForegroundWindow() == hwnd)

    def client_rect(hwnd):
        """(left, top, width, height) da area cliente da janela `hwnd`, em tela."""
        rc = wintypes.RECT()
        _user32.GetClientRect(hwnd, ctypes.byref(rc))
        pt = wintypes.POINT(0, 0)
        _user32.ClientToScreen(hwnd, ctypes.byref(pt))
        return pt.x, pt.y, rc.right - rc.left, rc.bottom - rc.top

    def monitor_rect():
        """(left, top, width, height) do monitor primario."""
        w = _user32.GetSystemMetrics(0)
        h = _user32.GetSystemMetrics(1)
        return 0, 0, w, h
else:
    def set_dpi_aware():
        pass

    def window_client_rect(title):
        return None

    def list_windows():
        return []

    def find_window_substring(sub):
        return None

    def client_rect(hwnd):
        return None

    def monitor_rect():
        return None

    def is_foreground(hwnd):
        return True
