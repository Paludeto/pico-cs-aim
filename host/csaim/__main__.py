"""Assistente de mira para CS 1.6 offline: captura a janela do Xash3D, detecta o
bot usando os assets locais (.mdl e .wad) sem calibracao manual, manda o erro
(em pixels, relativo ao CENTRO da tela) para a Pico pela serial e deixa o PID
de 1 kHz girar a mira ate o alvo.

  python -m csaim --port COM5 --team ct --show
  python -m csaim --port COM5 --team t --aim head --mode auto --kp 0.04 --deadband 4
  python -m csaim --dry-run --show                 # testa deteccao sem a Pico

Diferencas em relacao ao `tracker` (app de teste):
  * O erro e medido contra o CENTRO da janela (a mira do CS), nao contra o
    GetCursorPos: no jogo o mouse e capturado e move o angulo de visao.
  * O alvo vem de filtros multi-escala (HOG + cor Lab adaptada online ao mapa +
    movimento compensado por camera) treinados automaticamente nos `.mdl` e
    `.wad` locais — sem calibracao manual de cor.
  * `--invert-x/--invert-y` corrigem o sinal se a mira FUGIR do alvo em vez de
    convergir. Ao divergir, o failsafe de 100 ms do firmware ja zera a saida.

A saida so ocorre com o modo em AUTOMATICO (tecla 1 ou --mode auto) E o BOOTSEL
da placa habilitado. Perdendo o alvo, manda MEAS invalido e o firmware congela.

ATENCAO: so para a instalacao offline, LAN, contra bots. Nao use online.

Teclas (terminal OU janela de depuracao do --show em foco):
  controlador (iguais ao tracker):
    0/1/2  modo DESLIGADO/AUTOMATICO/IDENTIFICACAO
    k i d  seleciona Kp/Ki/Kd     l L     z zona morta     g ganho     f filtro D
    + / -  ajusta o selecionado    e estimador    s salva flash    o carrega flash
  detector:
    t  alterna time alvo (ALL -> CT -> T)     h  alterna mira (chest <-> head)
    [ / ]  limiar de confianca -/+            m  movimento compensado on/off
    n  mascara de HUD/arma on/off             u / y  inverte o sinal de X / Y
    w  salva configuracao (--calib)           v  janela de depuracao     q  sai
"""
import argparse
import csv
import os
import sys
import time

import serial

from common import protocol as P
from .capture import Grabber
from . import winutil_cs
from .winutil_cs import set_dpi_aware
from .detect_cs import CSConfig, create_detector

try:
    import cv2
except ImportError:
    cv2 = None

MODES = {"off": P.MODE_OFF, "auto": P.MODE_AUTO, "ident": P.MODE_IDENT}
TEAMS = ("all", "ct", "t")

ADJUST = {
    "k": (P.P_KP, "Kp", "mul", 1.1, 0.001, 15.9),
    "i": (P.P_KI, "Ki", "add", 0.5, 0.0, 15000.0),
    "d": (P.P_KD, "Kd", "add", 0.0002, 0.0, 0.0159),
    "l": (P.P_LATENCY, "L", "add", 1, 0, 127),
    "z": (P.P_DEADBAND, "zona morta", "add", 1, 0, 100),
    "g": (P.P_PLANT_GAIN, "ganho da planta", "mul", 1.02, 0.125, 8.0),
    "f": (P.P_D_SHIFT, "filtro D", "add", 1, 0, 8),
}

if sys.platform == "win32":
    import msvcrt

    def read_keys_term():
        keys = []
        while msvcrt.kbhit():
            c = msvcrt.getwch()
            if c in ("\x00", "\xe0"):
                msvcrt.getwch()
            else:
                keys.append(c)
        return keys
else:
    def read_keys_term():
        return []


# Teclas globais (funcionam com o JOGO em foco), via GetAsyncKeyState.
if sys.platform == "win32":
    import ctypes as _ct

    _GAKS = _ct.windll.user32.GetAsyncKeyState
    # F6 reseta lock | F7 chest/head | F8 alterna time (ALL/CT/T) | F9 arma/desarma | F10 inverte Y | F11 inverte X
    _HOTKEYS = {0x75: "reset", 0x76: "h", 0x77: "t", 0x78: "arm", 0x79: "y", 0x7A: "u"}
    _hk_prev = {}

    def read_hotkeys():
        acts = []
        for vk, tok in _HOTKEYS.items():
            down = bool(_GAKS(vk) & 0x8000)
            if down and not _hk_prev.get(vk):
                acts.append(tok)
            _hk_prev[vk] = down
        return acts
else:
    def read_hotkeys():
        return []


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="", help="serial virtual (CDC) da Pico, ex.: COM5 (dispensavel com --dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="roda sem serial/Pico (otimo p/ testar visao com --show)")
    ap.add_argument("--window", default="auto",
                    help="substring do titulo da janela do jogo (padrao: auto -> Counter-Strike/Xash)")
    ap.add_argument("--exact-title", action="store_true", help="--window e o titulo exato, nao substring")
    ap.add_argument("--roi", default="", help="left,top,width,height (em vez de --window)")
    ap.add_argument("--monitor", action="store_true", help="captura o monitor primario inteiro")
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--backend", choices=("auto", "dxcam", "mss"), default="auto")
    ap.add_argument("--mode", choices=tuple(MODES), default=None)
    ap.add_argument("--invert-x", action="store_true")
    ap.add_argument("--invert-y", action="store_true")
    ap.add_argument("--show", action="store_true", help="abre janela de depuracao (precisa de cv2)")
    # controlador (repassados ao MCU, como no tracker)
    ap.add_argument("--latency", type=int, default=None)
    ap.add_argument("--deadband", type=int, default=None)
    ap.add_argument("--d-shift", type=int, default=None)
    ap.add_argument("--id-amp", type=int, default=None)
    ap.add_argument("--plant-gain", type=float, default=None)
    ap.add_argument("--kp", type=float, default=None)
    ap.add_argument("--ki", type=float, default=None)
    ap.add_argument("--kd", type=float, default=None)
    ap.add_argument("--no-estimator", action="store_true")
    # detector (YOLO11-Pose GPU + assets locais `.mdl` ou fallback HOG+MLP CPU)
    ap.add_argument("--detector", choices=("auto", "yolo", "hog"), default=None,
                    help="backend de deteccao: auto (padrao: YOLO GPU se disponivel), yolo ou hog")
    ap.add_argument("--model", default=None, help="pesos YOLO (padrao: auto -> cs16_yolo11s.pt ou yolo11s-pose.pt)")
    ap.add_argument("--imgsz", type=int, default=None, help="resolucao de entrada do YOLO (padrao: 640)")
    ap.add_argument("--conf", type=float, default=None, help="limiar de confianca do YOLO (padrao: 0.42)")
    ap.add_argument("--team-thresh", type=float, default=None, help="limiar CT vs T dos .mdl (padrao: 0.45)")
    ap.add_argument("--assets", default="", help="pasta cstrike local com models/player/*.mdl (padrao: ~/cs16/cstrike)")
    ap.add_argument("--rebuild-assets", action="store_true", help="forca reconstrucao do cache dos assets")
    ap.add_argument("--team", choices=TEAMS, default=None, help="time alvo: all (padrao), ct ou t")
    ap.add_argument("--aim", choices=("chest", "head"), default=None, help="hitbox/keypoint alvo: chest (padrao) ou head")
    ap.add_argument("--priority", choices=("nearest", "crosshair"), default=None,
                    help="prioridade de alvo: nearest (padrao: mais proximo do jogador) ou crosshair (mais perto da mira)")
    ap.add_argument("--aim-bias", type=float, default=None, help="override manual da altura na caixa (0=topo, 1=base)")
    ap.add_argument("--thresh", type=float, default=None, help="limiar de probabilidade MLP 0..1 no modo hog (padrao: 0.72)")
    ap.add_argument("--no-upper", action="store_true", help="desliga o template de tronco/agachado (mais FPS)")
    ap.add_argument("--no-motion", action="store_true", help="desliga o reforco por movimento compensado")
    ap.add_argument("--no-hud-mask", action="store_true", help="desliga mascara automatica de HUD e arma")
    ap.add_argument("--left-hand", action="store_true", help="arma na mao esquerda (cl_righthand 0)")
    ap.add_argument("--no-online-bg", action="store_true", help="usa apenas as cores dos .wad sem adaptar ao mapa atual")
    ap.add_argument("--max-dist", type=float, default=None, help="raio (px) do centro p/ aceitar alvo; 0=sem limite")
    ap.add_argument("--calib", default="", help="JSON de configuracao do detector (carrega e salva)")
    ap.add_argument("--log-prefix", default="")
    ap.add_argument("--source", choices=("vision", "engine"), default="vision",
                    help="vision: captura + detector; engine: Xash3D modificado (cl_aimexport 1) via UDP local")
    ap.add_argument("--engine-port", type=int, default=27099)
    ap.add_argument("--through-walls", action="store_true",
                    help="(engine) aceita alvo sem linha de visada (so p/ depurar)")
    args = ap.parse_args(argv)
    if not args.dry_run and not args.port:
        ap.error("informe --port COMx (ou use --dry-run para testar apenas a deteccao).")
    return args


def initial_params(a):
    out = []
    for pid, val in ((P.P_KP, a.kp), (P.P_KI, a.ki), (P.P_KD, a.kd), (P.P_LATENCY, a.latency),
                     (P.P_DEADBAND, a.deadband), (P.P_D_SHIFT, a.d_shift), (P.P_ID_AMP, a.id_amp),
                     (P.P_PLANT_GAIN, a.plant_gain)):
        if val is not None:
            out.append((pid, P.to_raw(pid, val)))
    if a.no_estimator:
        out.append((P.P_EST_EN, 0))
    return out


def adjust(params, key, sign):
    pid, _, kind, step, lo, hi = ADJUST[key]
    cur = params.get(P.PARAM_NAMES[pid - 1], 0.0)
    new = max(cur, lo) * (step if sign > 0 else 1.0 / step) if kind == "mul" else cur + sign * step
    return pid, max(lo, min(hi, new))


def resolve_region(a):
    if a.roi:
        return None, tuple(int(v) for v in a.roi.split(","))
    if a.monitor:
        return None, winutil_cs.monitor_rect()
    if a.exact_title:
        return None, winutil_cs.window_client_rect(a.window)
    if a.window.lower() == "auto":
        found = None
        for cand in ("Counter-Strike", "Xash3D", "Xash", "Half-Life"):
            found = winutil_cs.find_window_substring(cand)
            if found is not None:
                break
    else:
        found = winutil_cs.find_window_substring(a.window)
    if found is None:
        titles = ", ".join(sorted({t for _, t in winutil_cs.list_windows()}))
        raise SystemExit(f"janela do jogo ('{a.window}') nao encontrada. Abertas: {titles}\n"
                         f"Abra o CS em modo janela/borderless, ou use --roi / --monitor.")
    hwnd, title = found
    print(f"janela: '{title}'")
    return hwnd, winutil_cs.client_rect(hwnd)


def build_config(a) -> CSConfig:
    cfg = CSConfig.load(a.calib) if (a.calib and os.path.exists(a.calib)) else CSConfig()
    if a.detector is not None:
        cfg.detector = a.detector
    if a.model is not None:
        cfg.yolo_model = a.model
    if a.imgsz is not None:
        cfg.yolo_imgsz = a.imgsz
    if a.conf is not None:
        cfg.yolo_conf = a.conf
    if a.team_thresh is not None:
        cfg.team_thresh = a.team_thresh
    if a.assets:
        cfg.assets_dir = a.assets
    if a.team is not None:
        cfg.team = a.team
    if a.aim is not None:
        cfg.aim_mode = a.aim
    if a.priority is not None:
        cfg.priority = a.priority
    if a.aim_bias is not None:
        cfg.aim_bias_override = a.aim_bias
    if a.thresh is not None:
        cfg.score_thresh = a.thresh
    if a.no_upper:
        cfg.use_upper = False
    if a.no_motion:
        cfg.use_motion = False
    if a.no_hud_mask:
        cfg.mask_hud = False
    if a.left_hand:
        cfg.left_hand = True
    if a.no_online_bg:
        cfg.online_bg = False
    if a.max_dist is not None:
        cfg.max_dist = a.max_dist
    return cfg


def debug_window_layout(region):
    """Escolhe escala e posicao da janela de debug FORA da regiao capturada.

    A captura e de tela (dxcam/mss): se a janela do cv2 cobrir o jogo, o detector
    passa a ver a propria janela (espelho infinito) e gera falsos positivos.
    Retorna (scale, x, y) em pixels fisicos (processo DPI-aware)."""
    left, top, w, h = region
    try:
        import ctypes
        sw = ctypes.windll.user32.GetSystemMetrics(0)
        sh = ctypes.windll.user32.GetSystemMetrics(1)
    except Exception:
        sw, sh = left + w + w // 2, top + h
    bar = 32                                    # barra de titulo da janela do cv2
    slots = [                                   # (largura livre, altura livre, x0, y0)
        (sw - (left + w), sh, left + w, 0),     # direita
        (left, sh, 0, 0),                       # esquerda
        (sw, sh - (top + h), 0, top + h),       # abaixo
        (sw, top, 0, 0),                        # acima
    ]
    best = (0.0, 0, 0)
    for fw, fh, x0, y0 in slots:
        if fw <= 0 or fh <= bar:
            continue
        s = min(1.0, fw / w, (fh - bar) / h)
        if s > best[0]:
            best = (s, x0, y0)
    if best[0] < 0.2:                           # sem espaco: 1/4 no canto oposto (cobre pouco)
        return 0.25, 0, 0
    return best


def main(argv=None):
    a = parse_args(argv)
    if cv2 is None:
        raise SystemExit("OpenCV (cv2) nao encontrado. Instale: pip install -r host/requirements.txt")
    set_dpi_aware()
    hwnd, region = resolve_region(a)
    if region is None or region[2] <= 0 or region[3] <= 0:
        raise SystemExit("nao foi possivel obter uma regiao de captura valida.")
    left, top, W, H = region
    center = (W / 2.0, H / 2.0)
    grabber = Grabber(region, a.backend)

    cfg = build_config(a)
    use_engine = (a.source == "engine")
    if use_engine:
        from .engine_src import EngineDetector
        det = EngineDetector(cfg, a.engine_port, require_visible=not a.through_walls)
    else:
        det = create_detector(cfg, force_rebuild=a.rebuild_assets, verbose=True)
    is_yolo = hasattr(det, "model")
    sign_x = -1 if a.invert_x else 1
    sign_y = -1 if a.invert_y else 1

    ser = None
    if not a.dry_run:
        ser = serial.Serial(a.port, 115200, timeout=0, write_timeout=0.2)
        ser.reset_input_buffer()

    prefix = a.log_prefix or time.strftime("csaim_%Y%m%d_%H%M%S")
    f_tel = open(prefix + ".csv", "w", newline="") if ser is not None else None
    f_meas = open(prefix + "_meas.csv", "w", newline="")
    w_tel = csv.writer(f_tel) if f_tel is not None else None
    w_meas = csv.writer(f_meas)
    if w_tel is not None:
        w_tel.writerow(("t",) + P.TELEM_FIELDS)
    w_meas.writerow(("t_capture", "seq", "valid", "ex", "ey", "aim_x", "aim_y"))

    port_lbl = "DRY-RUN" if ser is None else a.port
    print(f"captura: {grabber.backend} {region} centro={center} | serial: {port_lbl} | "
          f"team={cfg.team.upper()} aim={cfg.aim_mode} | log: {prefix}_meas.csv")
    print("ATENCAO: uso offline/LAN contra bots. Habilite o BOOTSEL e ponha o modo em AUTOMATICO (tecla 1 ou F9).")
    print("HOTKEYS GLOBAIS (com o JOGO em foco): F8 alterna time (ALL/CT/T) | F7 mira (chest/head) | "
          "F9 arma/desarma | F10 inverte Y | F11 inverte X | F6 reseta lock")

    if ser is not None:
        for pid, raw in initial_params(a):
            ser.write(P.pack_set_param(pid, raw))
        if a.mode is not None:
            ser.write(P.pack_set_mode(MODES[a.mode]))
        ser.write(P.pack_get_params())

    parser = P.FrameParser()
    params = {}
    selected, msg = "k", ""
    show = a.show
    armed = (a.mode == "auto")
    seq, period = 0, 1.0 / a.fps
    t0 = time.perf_counter()
    next_frame, next_print, next_rect_chk, last = t0, t0, t0 + 1.0, None
    last_img, last_aim = None, None
    dbg_layout = None

    def handle_key(key):
        nonlocal selected, msg, show, sign_x, sign_y, armed
        if key == "q":
            return False
        if ser is not None:
            if key in "012":
                ser.write(P.pack_set_mode(int(key)))
                armed = (key == "1")
            elif key in ADJUST:
                selected = key
            elif key in "+=-_" and params:
                pid, val = adjust(params, selected, +1 if key in "+=" else -1)
                ser.write(P.pack_set_param(pid, P.to_raw(pid, val)) + P.pack_get_params())
            elif key == "e" and params:
                ser.write(P.pack_set_param(P.P_EST_EN, 0 if params["est_en"] else 1) + P.pack_get_params())
            elif key == "s":
                ser.write(P.pack_save())
            elif key == "o":
                ser.write(P.pack_load() + P.pack_get_params())
        # ---- detector ----
        if key == "t":
            nxt = TEAMS[(TEAMS.index(cfg.team) + 1) % len(TEAMS)]
            det.set_team(nxt)
            msg = f"time alvo={nxt.upper()}"
        elif key == "h":
            cfg.aim_mode = "head" if cfg.aim_mode == "chest" else "chest"
            cfg.aim_bias_override = None
            msg = f"mira={cfg.aim_mode}"
        elif key == "reset":
            det.reset_lock()
            msg = "lock resetado"
        elif key == "m":
            cfg.use_motion = not cfg.use_motion
            msg = f"movimento {'on' if cfg.use_motion else 'off'}"
        elif key == "n":
            cfg.mask_hud = not cfg.mask_hud
            msg = f"hud_mask {'on' if cfg.mask_hud else 'off'}"
        elif key == "[":
            if is_yolo:
                cfg.yolo_conf = max(0.15, cfg.yolo_conf - 0.05)
                msg = f"conf={cfg.yolo_conf:.2f}"
            else:
                cfg.score_thresh = max(0.25, cfg.score_thresh - 0.05)
                msg = f"limiar={cfg.score_thresh:.2f}"
        elif key == "]":
            if is_yolo:
                cfg.yolo_conf = min(0.90, cfg.yolo_conf + 0.05)
                msg = f"conf={cfg.yolo_conf:.2f}"
            else:
                cfg.score_thresh = min(0.95, cfg.score_thresh + 0.05)
                msg = f"limiar={cfg.score_thresh:.2f}"
        elif key == "u":
            sign_x = -sign_x
            msg = f"sinal X={sign_x:+d}"
        elif key == "y":
            sign_y = -sign_y
            msg = f"sinal Y={sign_y:+d}"
        elif key == "w" and a.calib:
            cfg.save(a.calib)
            msg = f"config salva em {a.calib}"
        elif key == "v":
            show = not show
            if not show and cv2 is not None:
                cv2.destroyAllWindows()
        return True

    try:
        running = True
        while running:
            now = time.perf_counter()
            # Acompanha caso o usuario arraste/redimensione a janela do jogo
            if hwnd is not None and now >= next_rect_chk:
                next_rect_chk = now + 1.0
                new_r = winutil_cs.client_rect(hwnd)
                if new_r is not None and new_r[2] > 64 and new_r[3] > 64 and new_r != region:
                    region = new_r
                    left, top, W, H = region
                    center = (W / 2.0, H / 2.0)
                    grabber.left, grabber.top, grabber.w, grabber.h = region

            got_frame = False
            if use_engine:
                # Medicao vem pronta do motor a cada quadro renderizado; so envia
                # MEAS quando chega pacote novo. A captura e so p/ o --show.
                aim = det.detect(None, center, now)
                if det.fresh:
                    t_cap = now - t0
                    seq = (seq + 1) & 0xFF
                    last_aim = aim
                    if aim is None:
                        if ser is not None:
                            ser.write(P.pack_meas(seq, 0, 0, valid=False))
                        w_meas.writerow((f"{t_cap:.4f}", seq, 0, 0, 0, "", ""))
                    else:
                        ex = sign_x * (aim[0] - center[0])
                        ey = sign_y * (aim[1] - center[1])
                        if ser is not None:
                            ser.write(P.pack_meas(seq, ex, ey, valid=True))
                        w_meas.writerow((f"{t_cap:.4f}", seq, 1, round(ex), round(ey),
                                         f"{aim[0]:.1f}", f"{aim[1]:.1f}"))
                if show and now >= next_frame:
                    next_frame = max(next_frame + period, now)
                    img = grabber.grab()
                    if img is not None:
                        last_img, got_frame = img, True
            elif now >= next_frame:
                next_frame = max(next_frame + period, now)
                img = grabber.grab()
                t_cap = now - t0
                seq = (seq + 1) & 0xFF
                aim = det.detect(img, center, now) if img is not None else None
                last_img, last_aim = img, aim
                got_frame = (img is not None)
                if aim is None:
                    if ser is not None:
                        ser.write(P.pack_meas(seq, 0, 0, valid=False))
                    w_meas.writerow((f"{t_cap:.4f}", seq, 0, 0, 0, "", ""))
                else:
                    ex = sign_x * (aim[0] - center[0])
                    ey = sign_y * (aim[1] - center[1])
                    if ser is not None:
                        ser.write(P.pack_meas(seq, ex, ey, valid=True))
                    w_meas.writerow((f"{t_cap:.4f}", seq, 1, round(ex), round(ey), f"{aim[0]:.1f}", f"{aim[1]:.1f}"))

            keys = read_keys_term()
            if show and got_frame and cv2 is not None and last_img is not None:
                overlay = det.draw(last_img, center, last_aim)
                if dbg_layout is None or dbg_layout[0] != region:
                    dbg_layout = (region, debug_window_layout(region))
                    cv2.namedWindow("csaim (debug)", cv2.WINDOW_AUTOSIZE)
                    cv2.moveWindow("csaim (debug)", dbg_layout[1][1], dbg_layout[1][2])
                s = dbg_layout[1][0]
                if s < 0.999:
                    overlay = cv2.resize(overlay, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                cv2.imshow("csaim (debug)", overlay)
                k = cv2.waitKey(1) & 0xFF
                if k != 255:
                    keys.append(chr(k))
            for key in keys:
                if not handle_key(key):
                    running = False
            for tok in read_hotkeys():
                if tok == "arm":
                    if ser is not None:
                        armed = not armed
                        ser.write(P.pack_set_mode(P.MODE_AUTO if armed else P.MODE_OFF))
                        msg = "ARMADO (AUTO) [F9]" if armed else "OFF [F9]"
                else:
                    handle_key(tok)

            if ser is not None:
                data = ser.read(4096)
                if data:
                    t = time.perf_counter() - t0
                    for ftype, payload in parser.feed(data):
                        if ftype == P.T_TELEM:
                            last = P.unpack_telem(payload)
                            w_tel.writerow([f"{t:.4f}"] + [last[c] for c in P.TELEM_FIELDS])
                        elif ftype == P.T_PARAMS:
                            params = P.unpack_params(payload)
                        elif ftype == P.T_ACK:
                            src, err = payload[0], payload[1]
                            if err != P.ERR_OK:
                                msg = f"NACK (0x{src:02X}): {P.ERR_NAMES[err] if err < len(P.ERR_NAMES) else err}"
                            elif src == P.T_SAVE:
                                msg = "parametros salvos na flash"
                            elif src == P.T_LOAD:
                                msg = "parametros carregados da flash"

            if now >= next_print:
                next_print = now + 0.25
                thr_lbl = f"conf={cfg.yolo_conf:.2f}" if is_yolo else f"thr={cfg.score_thresh:.2f}"
                if ser is not None and params:
                    st = P.STATE_NAMES[last["state"]] if last and last["state"] < len(P.STATE_NAMES) else "?"
                    eh = f"({last['eh_x']:+5d},{last['eh_y']:+5d})" if last else "(  -  ,  -  )"
                    hab = last["enabled"] if last else "?"
                    lk = last["link_ok"] if last else "?"
                    line = (f"\r{st:<12} hab={hab} link={lk} e^={eh} "
                            f"Kp={params['kp']:.3f} L={params['latency']:.0f} zm={params['deadband']:.0f} "
                            f"team={cfg.team.upper()} aim={cfg.aim_mode} {thr_lbl} "
                            f"{det.dbg_last_ms:.1f}ms [{ADJUST[selected][1]}] {msg}")
                else:
                    aim_s = f"({last_aim[0]:.0f},{last_aim[1]:.0f})" if last_aim else "none"
                    line = (f"\rDRY-RUN team={cfg.team.upper()} aim={cfg.aim_mode} {thr_lbl} "
                            f"cands={len(det.dbg_cands)} alvo={aim_s} {det.dbg_last_ms:.1f}ms {msg}")
                print(line.ljust(160)[:160], end="", flush=True)
            time.sleep(0.0005)
    except KeyboardInterrupt:
        pass
    finally:
        if ser is not None:
            try:
                ser.write(P.pack_set_mode(P.MODE_OFF))      # desliga a saida ao sair
            except Exception:
                pass
            ser.close()
        if f_tel is not None:
            f_tel.close()
        f_meas.close()
        if cv2 is not None:
            cv2.destroyAllWindows()
        if a.calib:
            try:
                cfg.save(a.calib)
            except Exception:
                pass
        print(f"\nlogs: {prefix}_meas.csv" + (f", {prefix}.csv" if f_tel is not None else ""))


if __name__ == "__main__":
    main()
