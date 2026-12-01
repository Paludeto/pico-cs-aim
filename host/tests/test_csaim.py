"""Testes automatizados do modulo csaim (assets locais, mascara HUD,
compensacao de movimento de camera e deteccao multi-escala).

  python tests/test_csaim.py
"""
import os
import sys
import tempfile

import cv2
import numpy as np

HOST_DIR = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, HOST_DIR)

from csaim import assets_cs as A                                   # noqa: E402
from csaim.detect_cs import CSConfig, CSDetector, build_hud_mask, create_detector   # noqa: E402


def test_config_roundtrip():
    cfg = CSConfig(team="ct", aim_mode="head", score_thresh=0.72, max_dist=260.0)
    with tempfile.NamedTemporaryFile("w+", suffix=".json", delete=False) as tf:
        path = tf.name
    try:
        cfg.save(path)
        loaded = CSConfig.load(path)
        assert loaded.team == "ct"
        assert loaded.aim_mode == "head"
        assert abs(loaded.score_thresh - 0.72) < 1e-6
        assert abs(loaded.max_dist - 260.0) < 1e-6
    finally:
        os.remove(path)


def test_hud_mask():
    m_right = build_hud_mask(768, 1024, left_hand=False)
    m_left = build_hud_mask(768, 1024, left_hand=True)
    # Centro da tela (mira) sempre livre
    assert m_right[384, 512] == 255
    assert m_left[384, 512] == 255
    # Radar (topo-esquerdo) e barra inferior mascarados
    assert m_right[40, 40] == 0
    assert m_right[740, 512] == 0
    # Arma direita vs esquerda
    assert m_right[650, 900] == 0 and m_right[650, 100] == 255
    assert m_left[650, 100] == 0 and m_left[650, 900] == 255


def test_local_assets_and_detection():
    cdir = A.find_cstrike_dir()
    if cdir is None:
        print("skip test_local_assets_and_detection (pasta cs16/cstrike nao encontrada)")
        return

    models, wads = A.discover_assets(cdir)
    assert len(models) >= 8, f"esperava 8 modelos CT+T, achei {sorted(models)}"
    assert len(wads) >= 1, "nenhum .wad encontrado"

    # Carrega/usa o cache e verifica que um bot 3D sobre textura WAD e detectado (auto -> GPU YOLO ou HOG)
    cfg = CSConfig(team="ct", aim_mode="head", confirm_frames=1, online_bg=False)
    det = create_detector(cfg, verbose=False)

    wad_tex = A.load_wad_textures(wads, max_textures=30, seed=11)
    rng = np.random.default_rng(123)
    W, H = 800, 600
    bg = A._sample_bg_patch(wad_tex, H, W, rng)
    mdl = A.StudioMDL(models["gign"])
    bh, bw = 130, 65
    bx, by = 360, 210
    r = mdl.render("ref_aim_ak47", 0, 35.0, out_h=bh, out_w=bw, margin=2.0)
    al = (r["alpha"].astype(np.float32) / 255.0)[..., None]
    bg[by:by + bh, bx:bx + bw] = np.clip(
        r["bgr"] * al + bg[by:by + bh, bx:bx + bw] * (1.0 - al), 0, 255
    ).astype(np.uint8)

    aim = det.detect(bg, (W / 2.0, H / 2.0), now=1.0)
    assert aim is not None, "bot CT renderizado nao foi detectado"
    assert bx - 10 <= aim[0] <= bx + bw + 10, f"aim_x fora da caixa: {aim}"
    assert by - 10 <= aim[1] <= by + bh * 0.45, f"aim_y (head) fora da metade superior: {aim}"

    # Verifica compensacao de movimento de camera (giro de 6px em cena vazia nao explode motion)
    empty = A._sample_bg_patch(wad_tex, H, W, rng)
    shifted = np.roll(empty, 6, axis=1)
    det.reset_lock()
    det.detect(empty, (W / 2.0, H / 2.0), now=2.0)
    det.detect(shifted, (W / 2.0, H / 2.0), now=2.016)
    if det.dbg_motion_small is not None:
        active_frac = float(np.count_nonzero(det.dbg_motion_small)) / det.dbg_motion_small.size
        assert active_frac < 0.08, f"giro de camera gerou muito ruido de movimento: {active_frac:.2%}"


def test_engine_packet_and_projection():
    """Fonte ENGINE: parser do pacote AIMX (layout do cl_aimexport.c) + projecao GoldSrc."""
    from csaim import engine_src as E

    W, H, FX, FY = 1280, 720, 106.26, 73.74
    org, ang = (0.0, 0.0, 64.0), (0.0, 90.0, 0.0)        # olhando para +Y
    # ponto a frente no eixo da camera -> centro exato
    sx, sy = E.project((0.0, 500.0, 64.0), org, ang, FX, FY, W, H)
    assert abs(sx - W / 2) < 1e-6 and abs(sy - H / 2) < 1e-6
    # a direita (yaw 90 olha p/ +Y; direita = +X) -> x > centro; acima -> y < centro
    sx, sy = E.project((50.0, 500.0, 114.0), org, ang, FX, FY, W, H)
    assert sx > W / 2 and sy < H / 2
    assert E.project((0.0, -500.0, 64.0), org, ang, FX, FY, W, H) is None   # atras
    # pitch positivo = olhando para baixo -> ponto no horizonte sobe na tela
    _, sy = E.project((0.0, 500.0, 64.0), org, (10.0, 90.0, 0.0), FX, FY, W, H)
    assert sy < H / 2

    hdr = E.HDR.pack(b"AIMX", 1, 2, 7, 1.5, *org, *ang, FX, FY, W, H, 1, 16)
    alive = E.PLR.pack(2, E.F_CURRENT | E.F_VIS_HEAD | E.F_VIS_CHEST, 3, 3,
                       0.0, 500.0, 38.0, 19, 4, 0, b"gign")
    dead = E.PLR.pack(3, E.F_CURRENT | E.F_VIS_HEAD | E.F_VIS_CHEST, 0, 0,
                      30.0, 400.0, 38.0, 105, 0, 32, b"leet")
    assert E.HDR.size == 56 and E.PLR.size == 40      # == sizeof() no C (pack 1)
    p = E.parse_packet(hdr + alive + dead)
    assert p is not None and p["players"][0]["model"] == "gign" and len(p["players"]) == 2

    class Cfg:
        team = "all"; aim_mode = "head"; max_dist = 0
    det = E.EngineDetector.__new__(E.EngineDetector)
    det.cfg, det.require_visible, det.dead_solid = Cfg(), True, 0
    det.pkt, det.n_pkts, det._lock_idx = p, 1, None
    det.poll = lambda: False
    import time as _t
    det.pkt_t = _t.perf_counter()
    aim = det.detect(None, (W / 2, H / 2))
    assert aim is not None and len(det.dbg_cands) == 1 and det.dbg_cands[0].model == "gign"
    Cfg.team = "t"                                     # gign e CT -> rejeitado
    assert det.detect(None, (W / 2, H / 2)) is None

    # Priorizacao por proximidade 3D ao jogador (nearest) vs proximidade da mira (crosshair)
    far_center = E.PLR.pack(2, E.F_CURRENT | E.F_VIS_HEAD | E.F_VIS_CHEST, 3, 3,
                            0.0, 900.0, 38.0, 19, 4, 0, b"gign")       # longe (900u), no centro exato da mira
    near_side = E.PLR.pack(3, E.F_CURRENT | E.F_VIS_HEAD | E.F_VIS_CHEST, 3, 3,
                           80.0, 220.0, 38.0, 19, 4, 0, b"sas")        # muito mais perto (234u), deslocado p/ direita
    p2 = E.parse_packet(hdr + far_center + near_side)
    det.pkt = p2
    Cfg.team = "ct"
    Cfg.priority = "nearest"
    det._lock_idx = None
    aim_near = det.detect(None, (W / 2, H / 2))
    assert aim_near is not None and det._lock_idx == 3, f"esperava alvo mais proximo (#3), obteve #{det._lock_idx}"
    # Mesmo travado no longe (#2), troca p/ #3 porque 234 < 0.75 * 900
    det._lock_idx = 2
    det.detect(None, (W / 2, H / 2))
    assert det._lock_idx == 3
    # No modo crosshair, escolhe o mais perto da mira (#2)
    Cfg.priority = "crosshair"
    det._lock_idx = None
    det.detect(None, (W / 2, H / 2))
    assert det._lock_idx == 2


def test_ident_engine_recovers_gain_and_latency():
    """A analise do ident_engine recupera k e L conhecidos de dados sinteticos."""
    from csaim import ident_engine as IE
    from common import protocol as Pr

    rng = np.random.default_rng(3)
    K, L, OFF = 0.066, 0.023, 12.5                       # graus/contagem, s, relogio host-pico
    t = np.arange(0, 3.9, 0.005)                         # telemetria a cada 5 ms
    u = np.zeros_like(t)
    u[(t >= 0.2) & (t < 0.45)] = 8 * 5                   # degrau +A (8/ms * 5 ms)
    u[(t >= 0.65) & (t < 0.9)] = -8 * 5
    chips = rng.choice([-40, 40], size=200)
    m = t >= 1.1
    u[m] = chips[((t[m] - 1.1) / 0.02).astype(int) % 200]
    tel = [(ti + OFF + 0.001 * rng.random(), int(ti * 1e6), Pr.MODE_IDENT, 1, int(ui), int(ui), 0)
           for ti, ui in zip(t, u)]
    ta = np.arange(0.0, 4.0, 1 / 180.0)
    cum = np.interp(ta - L, t, np.cumsum(u))
    yaw = 90.0 - K * cum + rng.normal(0, 0.01, len(ta))
    pitch = np.clip(0.02 * cum * 0 + K * 0.1 * cum, -89, 89)   # pitch com ganho 10x menor
    ang = [(ti + OFF, p, (y + 180) % 360 - 180, 106.26, 73.74, 1280, 720) for ti, p, y in zip(ta, pitch, yaw)]
    r = IE.analyze(tel, ang)
    Ly, ky = r["yaw"][0], r["yaw"][1]
    assert abs(abs(ky) - K) / K < 0.02, ky
    assert abs(Ly - 23) <= 2, Ly
    assert r["pitch"] is not None and abs(r["pitch"][1] - K * 0.1) / (K * 0.1) < 0.05


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
