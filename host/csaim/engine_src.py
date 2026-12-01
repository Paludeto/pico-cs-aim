"""Fonte de medicao "engine": recebe do Xash3D modificado (cvar `cl_aimexport 1`)
a camera exata do quadro renderizado + os jogadores, e devolve o ponto de mira
em PIXELS da janela, no mesmo formato do detector por visao. Assim o resto do
csaim (erro relativo ao centro -> MEAS -> PID de 1 kHz na Pico) nao muda.

Somente para a build local/offline (o proprio motor envia por UDP para
127.0.0.1); nada e lido da memoria de outro processo.
"""
from __future__ import annotations

import math
import socket
import struct
import time

import numpy as np

AIMX_PORT = 27099
HDR = struct.Struct("<4sHHIf3f3f2f2hBB2x")          # aimx_header_t (56 bytes)
PLR = struct.Struct("<BBBB3fhhI16s")                 # aimx_player_t (40 bytes)
F_CURRENT, F_VIS_HEAD, F_VIS_CHEST, F_DUCK, F_NODRAW = 1, 2, 4, 8, 16

CT_MODELS = {"gign", "gsg9", "sas", "urban", "vip", "spetsnaz"}
T_MODELS = {"terror", "leet", "arctic", "guerilla", "militia"}

# Pontos de mira (unidades do mundo) acima da origem = centro do hull.
# Em pe: hull 72 (origem a 36 do chao); agachado: hull 36 (origem a 18 do chao).
AIM_DZ = {("head", False): 26.0, ("head", True): 14.0,
          ("chest", False): 10.0, ("chest", True): 4.0}


def team_of(model: str) -> str:
    m = model.lower()
    if m in CT_MODELS:
        return "ct"
    if m in T_MODELS:
        return "t"
    return "?"


def angle_vectors(pitch: float, yaw: float, roll: float):
    """AngleVectors do Quake/GoldSrc (pitch positivo = olhando para baixo)."""
    sp, cp = math.sin(math.radians(pitch)), math.cos(math.radians(pitch))
    sy, cy = math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
    sr, cr = math.sin(math.radians(roll)), math.cos(math.radians(roll))
    fwd = np.array([cp * cy, cp * sy, -sp])
    right = np.array([-sr * sp * cy + cr * sy, -sr * sp * sy - cr * cy, -sr * cp])
    up = np.array([cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp])
    return fwd, right, up


def project(point, vieworg, angles, fov_x: float, fov_y: float, w: float, h: float):
    """Projeta um ponto do mundo em pixels da viewport. None se atras da camera."""
    fwd, right, up = angle_vectors(*angles)
    d = np.asarray(point, dtype=np.float64) - np.asarray(vieworg, dtype=np.float64)
    x = float(d @ fwd)
    if x <= 1.0:
        return None
    y, z = float(d @ right), float(d @ up)
    sx = w * 0.5 * (1.0 + (y / x) / math.tan(math.radians(fov_x) * 0.5))
    sy = h * 0.5 * (1.0 - (z / x) / math.tan(math.radians(fov_y) * 0.5))
    return sx, sy


def parse_packet(data: bytes):
    if len(data) < HDR.size or data[:4] != b"AIMX":
        return None
    (_m, ver, count, seq, t, ox, oy, oz, pitch, yaw, roll, fx, fy,
     vw, vh, local, maxcl) = HDR.unpack_from(data, 0)
    if ver != 1 or len(data) < HDR.size + count * PLR.size:
        return None
    players = []
    for i in range(count):
        idx, flags, solid, movetype, px, py, pz, seqn, gait, eff, model = PLR.unpack_from(
            data, HDR.size + i * PLR.size)
        players.append({
            "index": idx, "flags": flags, "solid": solid, "movetype": movetype,
            "origin": (px, py, pz), "sequence": seqn, "gait": gait, "effects": eff,
            "model": model.split(b"\0", 1)[0].decode("ascii", "replace"),
        })
    return {"seq": seq, "time": t, "vieworg": (ox, oy, oz), "angles": (pitch, yaw, roll),
            "fov_x": fx, "fov_y": fy, "vp": (vw, vh), "local": local, "maxclients": maxcl,
            "players": players}


class Target:
    __slots__ = ("index", "aim", "team", "model", "dist_px", "dist_3d", "visible", "bbox", "score", "kind", "motion")

    def __init__(self, index, aim, team, model, dist_px, dist_3d, visible, bbox):
        self.index, self.aim, self.team, self.model = index, aim, team, model
        self.dist_px, self.dist_3d, self.visible, self.bbox = dist_px, dist_3d, visible, bbox
        self.score, self.kind, self.motion = 1.0, team, 0.0


class EngineDetector:
    """Mesma interface do detector por visao: detect/draw/set_team/reset_lock."""

    def __init__(self, cfg, port: int = AIMX_PORT, require_visible: bool = True,
                 dead_solid: int | None = 0, verbose: bool = True):
        self.cfg = cfg
        self.require_visible = require_visible
        self.dead_solid = dead_solid          # SOLID_NOT (0) = morto/espectador
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 16)
        self.sock.bind(("127.0.0.1", port))
        self.sock.setblocking(False)
        self.pkt = None
        self.pkt_t = 0.0
        self.fresh = False                    # chegou pacote novo nesta chamada?
        self.n_pkts = 0
        self._lock_idx: int | None = None
        self.dbg_cands: list[Target] = []
        self.dbg_rejected: list = []
        self.dbg_last_ms = 0.0
        if verbose:
            print(f"[csaim] fonte ENGINE: ouvindo UDP 127.0.0.1:{port} (no jogo: cl_aimexport 1)")

    # -- interface compativel -------------------------------------------------
    def set_team(self, team: str):
        self.cfg.team = team
        self._lock_idx = None

    def reset_lock(self):
        self._lock_idx = None

    def poll(self) -> bool:
        """Esvazia o socket e guarda so o pacote mais recente."""
        got = False
        while True:
            try:
                data = self.sock.recv(4096)
            except (BlockingIOError, OSError):
                break
            p = parse_packet(data)
            if p is not None:
                self.pkt, got = p, True
                self.n_pkts += 1
        if got:
            self.pkt_t = time.perf_counter()
        return got

    def detect(self, img, center, now=None):
        t0 = time.perf_counter()
        self.fresh = self.poll()
        p = self.pkt
        if p is None or (t0 - self.pkt_t) > 0.25:
            self.dbg_cands = []
            self.dbg_last_ms = (time.perf_counter() - t0) * 1000.0
            return None
        vw, vh = p["vp"]
        cx, cy = vw * 0.5, vh * 0.5
        cands: list[Target] = []
        rejected = []
        for pl in p["players"]:
            fl = pl["flags"]
            if not (fl & F_CURRENT) or (fl & F_NODRAW):
                continue
            if self.dead_solid is not None and pl["solid"] == self.dead_solid:
                continue
            team = team_of(pl["model"])
            duck = bool(fl & F_DUCK)
            dz = AIM_DZ[(self.cfg.aim_mode, duck)]
            ox, oy, oz = pl["origin"]
            aim = project((ox, oy, oz + dz), p["vieworg"], p["angles"], p["fov_x"], p["fov_y"], vw, vh)
            # So alvos DENTRO da tela: perto do plano da camera a projecao explode
            # (visto ao vivo: lock seguindo bot que saiu pela lateral -> e=24000 px)
            if aim is None or not (0.0 <= aim[0] < vw and 0.0 <= aim[1] < vh):
                continue
            top = project((ox, oy, oz + (18.0 if duck else 36.0)), p["vieworg"], p["angles"],
                          p["fov_x"], p["fov_y"], vw, vh)
            bot = project((ox, oy, oz - (18.0 if duck else 36.0)), p["vieworg"], p["angles"],
                          p["fov_x"], p["fov_y"], vw, vh)
            bbox = None
            if top and bot:
                hh = max(4.0, bot[1] - top[1])
                bbox = (aim[0] - hh * 0.25, top[1], hh * 0.5, hh)
            visible = bool(fl & (F_VIS_HEAD if self.cfg.aim_mode == "head" else F_VIS_CHEST))
            dist = math.hypot(aim[0] - cx, aim[1] - cy)
            vx, vy, vz = p["vieworg"]
            dist_3d = math.sqrt((ox - vx) ** 2 + (oy - vy) ** 2 + (oz - vz) ** 2)
            tg = Target(pl["index"], aim, team, pl["model"], dist, dist_3d, visible, bbox)
            if self.cfg.team != "all" and team != self.cfg.team:
                rejected.append((bbox, team.upper(), 1.0) if bbox else None)
                continue
            if self.require_visible and not visible:
                rejected.append((bbox, "oculto", 1.0) if bbox else None)
                continue
            if self.cfg.max_dist and dist > self.cfg.max_dist:
                continue
            cands.append(tg)
        self.dbg_cands = cands
        self.dbg_rejected = [r for r in rejected if r]
        prio = getattr(self.cfg, "priority", "nearest")
        key_fn = (lambda c: c.dist_3d) if prio == "nearest" else (lambda c: c.dist_px)
        best = None
        if self._lock_idx is not None:
            locked = next((c for c in cands if c.index == self._lock_idx), None)
            if locked is not None:
                best = locked
                # Em modo nearest, troca o lock se outro alvo visivel estiver bem mais proximo (<75%)
                if prio == "nearest" and cands:
                    closest = min(cands, key=lambda c: c.dist_3d)
                    if closest.index != locked.index and closest.dist_3d < locked.dist_3d * 0.75:
                        best = closest
        if best is None and cands:
            best = min(cands, key=key_fn)
        self._lock_idx = best.index if best else None
        self.dbg_last_ms = (time.perf_counter() - t0) * 1000.0
        if best is None:
            return None
        # converte da viewport do motor para a regiao capturada (normalmente iguais)
        sx = center[0] / cx if cx else 1.0
        sy = center[1] / cy if cy else 1.0
        return (best.aim[0] * sx, best.aim[1] * sy)

    def draw(self, bgr, center, chosen):
        import cv2
        img = np.ascontiguousarray(bgr[..., :3]).copy()
        cx, cy = int(center[0]), int(center[1])
        cv2.drawMarker(img, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 18, 1)
        if self.cfg.max_dist:
            cv2.circle(img, (cx, cy), int(self.cfg.max_dist), (90, 90, 90), 1)
        for (bx, by, bw, bh), lbl, _ in self.dbg_rejected:
            cv2.rectangle(img, (int(bx), int(by)), (int(bx + bw), int(by + bh)), (130, 130, 130), 1)
            cv2.putText(img, lbl, (int(bx), max(14, int(by) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (160, 160, 160), 1, cv2.LINE_AA)
        for c in self.dbg_cands:
            col = (255, 200, 40) if c.team == "ct" else (40, 140, 255)
            if c.bbox:
                bx, by, bw, bh = c.bbox
                cv2.rectangle(img, (int(bx), int(by)), (int(bx + bw), int(by + bh)), col, 2)
            cv2.circle(img, (int(c.aim[0]), int(c.aim[1])), 4, col, -1)
            cv2.putText(img, f"{c.model}#{c.index}", (int(c.aim[0]) + 6, int(c.aim[1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        if chosen is not None:
            cv2.circle(img, (int(chosen[0]), int(chosen[1])), 7, (0, 0, 255), 2)
            cv2.line(img, (cx, cy), (int(chosen[0]), int(chosen[1])), (0, 0, 255), 1)
        txt = (f"ENGINE team={self.cfg.team.upper()} aim={self.cfg.aim_mode} "
               f"cands={len(self.dbg_cands)} pkts={self.n_pkts}")
        cv2.rectangle(img, (0, 0), (min(img.shape[1], 600), 26), (15, 15, 15), -1)
        cv2.putText(img, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        return img
