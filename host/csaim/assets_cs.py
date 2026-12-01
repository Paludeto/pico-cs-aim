"""Carregamento de assets locais do CS 1.6 (StudioMDL v10 + WAD3) e treino
automatico em 2 estagios (propostas multi-escala + verificador MLP ReLU).

Le diretamente os modelos 3D dos bots (`models/player/<nome>/<nome>.mdl`) e as
texturas reais dos mapas (`*.wad`) da instalacao local offline do CS 1.6:

  - Estagio 1 (Propostas rapidas, ~8 ms/quadro): filtro linear multi-canal
    compacto (12x6 e 8x6 celulas) em piramide multi-escala, calibrado para
    alta revocacao (passa os ~18 melhores candidatos).
  - Estagio 2 (Verificador nao-linear, ~1.5 ms/quadro): MLP ReLU de 2 camadas
    (em NumPy puro) sobre recortes em resolucao nativa com margem de contexto
    (16x8 / 10x8 + feicoes figura-fundo de borda vs centro), treinado com
    Hard Negative Mining diretamente sobre os falsos positivos do Estagio 1.

Por ser nao-linear, o Estagio 2 aprende separadamente cada modelo de uniforme
(ex.: `arctic` branco + `terror` preto + `leet` verde, sem diluir em cinza) e
separa CT vs T com alta precisao. Tudo e salvo em cache `.npz` (~15 ms p/ abrir).
"""
from __future__ import annotations

import glob
import hashlib
import math
import os
import struct
import time

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


CT_MODELS = ("gign", "gsg9", "sas", "urban")
T_MODELS = ("terror", "leet", "arctic", "guerilla")
ALL_MODELS = CT_MODELS + T_MODELS

LAB_BINS = (10, 20, 20)
N_FEAT_CH = 8
CELL_SIZE = 4
# Estagio 1 (propostas rapidas)
S1_FULL_CELLS = (12, 6)     # 48x24 px
S1_UPPER_CELLS = (8, 6)     # 32x24 px
# Estagio 2 (verificador MLP em resolucao maior com 15% de contexto de fundo)
S2_FULL_CELLS = (16, 8)     # 64x32 px
S2_UPPER_CELLS = (10, 8)    # 40x32 px
S2_CTX_MARGIN = 0.14
MLP_HIDDEN = 48
PACK_VERSION = 8

_SPECIAL_WAD_PREFIXES = (
    "{", "SKY", "CLIP", "HINT", "SKIP", "ORIGIN", "AAATRIGGER", "NULL", "BEVEL", "BLACK", "WHITE",
)


# ---------------------------------------------------------------------------
# Descoberta automatica da pasta `cstrike` local
# ---------------------------------------------------------------------------

def find_cstrike_dir(hint: str = "") -> str | None:
    """Localiza a pasta `cstrike` contendo `models/player/*.mdl`."""
    candidates = []
    if hint:
        candidates.extend([hint, os.path.join(hint, "cstrike")])
    for env_key in ("CS16_DIR", "CS16_CSTRIKE"):
        val = os.environ.get(env_key, "")
        if val:
            candidates.extend([val, os.path.join(val, "cstrike")])
    home = os.path.expanduser("~")
    candidates.extend([
        os.path.join(home, "cs16", "cstrike"),
        os.path.join(home, "cs16"),
        r"C:\cs16\cstrike",
        r"C:\Program Files (x86)\Steam\steamapps\common\Half-Life\cstrike",
    ])
    for cand in candidates:
        if not cand:
            continue
        c = os.path.abspath(os.path.expanduser(cand))
        player_dir = os.path.join(c, "models", "player")
        if os.path.isdir(player_dir) and glob.glob(os.path.join(player_dir, "*", "*.mdl")):
            return c
    return None


def discover_assets(cstrike_dir: str) -> tuple[dict[str, str], list[str]]:
    """Retorna ({nome_modelo: caminho_mdl}, [caminhos_wad])."""
    models: dict[str, str] = {}
    player_dir = os.path.join(cstrike_dir, "models", "player")
    for name in ALL_MODELS:
        p = os.path.join(player_dir, name, f"{name}.mdl")
        if os.path.isfile(p):
            models[name] = p
    wads = sorted(glob.glob(os.path.join(cstrike_dir, "*.wad")))
    return models, wads


# ---------------------------------------------------------------------------
# Parser GoldSrc StudioMDL v10 + renderizador 3D por software
# ---------------------------------------------------------------------------

def _euler_to_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array([
        [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
        [cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx],
        [-sy,     cy * sx,                cx * cy],
    ], dtype=np.float32)


def _decode_rle(data: bytes, base: int, frame: int) -> int:
    pos = base
    k = frame
    n = len(data)
    while pos + 2 <= n:
        valid, total = data[pos], data[pos + 1]
        if total == 0:
            return 0
        if k < total:
            idx = k if k < valid else (valid - 1)
            return struct.unpack_from("<h", data, pos + 2 * (1 + idx))[0]
        k -= total
        pos += 2 * (1 + valid)
    return 0


class StudioMDL:
    """Leitor e renderizador 3D leve para arquivos GoldSrc StudioMDL v10 (.mdl)."""

    def __init__(self, path: str):
        self.path = path
        self.name = os.path.splitext(os.path.basename(path))[0].lower()
        with open(path, "rb") as f:
            data = f.read()
        self._raw = data
        magic, ver = struct.unpack_from("<4si", data, 0)
        if magic != b"IDST" or ver != 10:
            raise ValueError(f"MDL invalido ({magic!r}, v={ver}): {path}")

        (nbones, boneidx, _, _, nhb, hbidx, nseq, seqidx, _, _,
         ntex, texidx, _texdata, nskinref, _nskinfam, skinidx,
         _nbp, bpidx) = struct.unpack_from("<18i", data, 140)

        self.bones = []
        for i in range(nbones):
            off = boneidx + i * 112
            parent = struct.unpack_from("<i", data, off + 32)[0]
            vals = np.array(struct.unpack_from("<6f", data, off + 64), dtype=np.float32)
            scales = np.array(struct.unpack_from("<6f", data, off + 88), dtype=np.float32)
            self.bones.append((parent, vals, scales))

        self.textures = []
        for i in range(ntex):
            off = texidx + i * 80
            _tflags, tw, th, toff = struct.unpack_from("<4i", data, off + 64)
            pix = np.frombuffer(data, dtype=np.uint8, count=tw * th, offset=toff).reshape(th, tw)
            pal = np.frombuffer(data, dtype=np.uint8, count=256 * 3, offset=toff + tw * th).reshape(256, 3)
            self.textures.append(pal[pix][..., ::-1].copy())

        skinrefs = struct.unpack_from(f"<{nskinref}h", data, skinidx)

        self.seqs: dict[str, tuple[int, int, int]] = {}
        for i in range(nseq):
            off = seqidx + i * 176
            sname = data[off:off + 32].split(b"\0")[0].decode("latin1")
            nframes = struct.unpack_from("<i", data, off + 56)[0]
            nblends, animidx = struct.unpack_from("<2i", data, off + 120)
            seqgrp = struct.unpack_from("<i", data, off + 156)[0]
            if seqgrp == 0 and nframes > 0:
                self.seqs[sname] = (nframes, max(1, nblends), animidx)

        self.hitboxes = []
        for i in range(nhb):
            bone, grp, x0, y0, z0, x1, y1, z1 = struct.unpack_from("<2i6f", data, hbidx + i * 32)
            ctr = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5], dtype=np.float32)
            self.hitboxes.append((bone, grp, ctr))

        _nmod, _base, modidx = struct.unpack_from("<3i", data, bpidx + 64)
        (_mtype, _bnd, nmesh, meshidx, nverts, vinfo, vidx,
         _nnorms, _ninfo, _nidx) = struct.unpack_from("<if8i", data, modidx + 64)
        self.vbones = np.frombuffer(data, dtype=np.uint8, count=nverts, offset=vinfo).copy()
        self.verts = np.frombuffer(data, dtype=np.float32, count=nverts * 3, offset=vidx).reshape(nverts, 3).copy()

        tris = []
        for mi in range(nmesh):
            _ntris, triidx, sref, _, _ = struct.unpack_from("<5i", data, meshidx + mi * 20)
            ti = skinrefs[sref]
            pos = triidx
            while True:
                cnt = struct.unpack_from("<h", data, pos)[0]
                pos += 2
                if cnt == 0:
                    break
                is_strip = cnt > 0
                k = abs(cnt)
                seq_v = []
                for _ in range(k):
                    vi, _ni, s, t = struct.unpack_from("<4h", data, pos)
                    pos += 8
                    seq_v.append((vi, s, t))
                if is_strip:
                    for j in range(k - 2):
                        if j % 2 == 0:
                            tris.append((ti, seq_v[j], seq_v[j + 1], seq_v[j + 2]))
                        else:
                            tris.append((ti, seq_v[j + 1], seq_v[j], seq_v[j + 2]))
                else:
                    for j in range(1, k - 1):
                        tris.append((ti, seq_v[0], seq_v[j], seq_v[j + 1]))
        self.tris = tris

    def _pose_bones(self, seq_name: str, frame: int = 0) -> list[np.ndarray]:
        info = self.seqs.get(seq_name)
        if info is None:
            info = self.seqs.get("idle1", next(iter(self.seqs.values())))
        nframes, nblends, animidx = info
        frame = frame % max(1, nframes)
        blend_idx = nblends // 2
        blend_base = animidx + blend_idx * len(self.bones) * 12
        data = self._raw
        mats: list[np.ndarray] = []
        for i, (parent, vals, scales) in enumerate(self.bones):
            aoff = blend_base + i * 12
            offs = struct.unpack_from("<6H", data, aoff)
            v = vals.copy()
            for j in range(6):
                if offs[j] != 0:
                    v[j] += _decode_rle(data, aoff + offs[j], frame) * scales[j]
            M = np.eye(4, dtype=np.float32)
            M[:3, :3] = _euler_to_mat(v[3], v[4], v[5])
            M[:3, 3] = v[:3]
            if parent >= 0:
                M = mats[parent] @ M
            mats.append(M)
        return mats

    def render(self, seq_name: str = "idle1", frame: int = 0, yaw_deg: float = 0.0,
               out_h: int = 64, out_w: int = 32, margin: float = 2.0,
               light_dir: tuple[float, float, float] = (0.45, 0.35, 0.82),
               ambient: float = 0.55) -> dict:
        """Renderiza o modelo em 3D e retorna BGR, mascara alpha e hitboxes projetadas."""
        mats = self._pose_bones(seq_name, frame)
        M_v = np.stack([mats[b] for b in self.vbones], axis=0)
        v_w = np.einsum("nij,nj->ni", M_v[:, :3, :3], self.verts) + M_v[:, :3, 3]

        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        v_r = v_w @ Rz.T

        xs = -v_r[:, 1]
        ys = -v_r[:, 2]
        zs = v_r[:, 0]

        xmin, xmax = float(xs.min()), float(xs.max())
        ymin, ymax = float(ys.min()), float(ys.max())
        cx_w, cy_w = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        scale = min((out_w - 2 * margin) / max(xmax - xmin, 1e-3),
                    (out_h - 2 * margin) / max(ymax - ymin, 1e-3))
        px = (xs - cx_w) * scale + out_w * 0.5
        py = (ys - cy_w) * scale + out_h * 0.5

        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        alpha = np.zeros((out_h, out_w), dtype=np.uint8)
        zbuf = np.full((out_h, out_w), -1e9, dtype=np.float32)

        ld = np.array(light_dir, dtype=np.float32)
        ld /= max(float(np.linalg.norm(ld)), 1e-6)
        diffuse = max(0.0, 1.0 - ambient)

        for ti, a, b, cv_t in self.tris:
            i0, i1, i2 = a[0], b[0], cv_t[0]
            x0, y0, z0 = px[i0], py[i0], zs[i0]
            x1, y1, z1 = px[i1], py[i1], zs[i1]
            x2, y2, z2 = px[i2], py[i2], zs[i2]
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-4:
                continue
            bx0 = max(0, int(math.floor(min(x0, x1, x2))))
            bx1 = min(out_w - 1, int(math.ceil(max(x0, x1, x2))))
            by0 = max(0, int(math.floor(min(y0, y1, y2))))
            by1 = min(out_h - 1, int(math.ceil(max(y0, y1, y2))))
            if bx1 < bx0 or by1 < by0:
                continue
            fn = np.cross(v_r[i1] - v_r[i0], v_r[i2] - v_r[i0])
            fn_n = float(np.linalg.norm(fn))
            shade = ambient + diffuse * abs(float(np.dot(fn / (fn_n + 1e-6), ld)))

            gy, gx = np.mgrid[by0:by1 + 1, bx0:bx1 + 1]
            w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
            w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
            if not np.any(inside):
                continue
            z = w0 * z0 + w1 * z1 + w2 * z2
            sub_z = zbuf[by0:by1 + 1, bx0:bx1 + 1]
            upd = inside & (z > sub_z)
            if not np.any(upd):
                continue
            sub_z[upd] = z[upd]
            tex = self.textures[ti]
            th, tw = tex.shape[:2]
            u = np.clip((w0[upd] * a[1] + w1[upd] * b[1] + w2[upd] * cv_t[1]).astype(np.int32), 0, tw - 1)
            v_uv = np.clip((w0[upd] * a[2] + w1[upd] * b[2] + w2[upd] * cv_t[2]).astype(np.int32), 0, th - 1)
            cols = np.clip(tex[v_uv, u].astype(np.float32) * shade, 0, 255).astype(np.uint8)
            canvas[by0:by1 + 1, bx0:bx1 + 1][upd] = cols
            alpha[by0:by1 + 1, bx0:bx1 + 1][upd] = 255

        def _proj_grp(target_grp: int, fallback_v: float) -> tuple[float, float]:
            pts = []
            for hb_bone, grp, ctr in self.hitboxes:
                if grp == target_grp:
                    hw = mats[hb_bone][:3, :3] @ ctr + mats[hb_bone][:3, 3]
                    hr = hw @ Rz.T
                    hx = (-hr[1] - cx_w) * scale + out_w * 0.5
                    hy = (-hr[2] - cy_w) * scale + out_h * 0.5
                    pts.append((float(hx), float(hy)))
            if not pts:
                return out_w * 0.5, out_h * fallback_v
            arr = np.array(pts, dtype=np.float32)
            return float(arr[:, 0].mean()), float(arr[:, 1].mean())

        head_xy = _proj_grp(1, 0.16)
        chest_xy = _proj_grp(2, 0.29)
        return {
            "bgr": canvas,
            "alpha": alpha,
            "head_uv": (head_xy[0] / out_w, head_xy[1] / out_h),
            "chest_uv": (chest_xy[0] / out_w, chest_xy[1] / out_h),
        }


# ---------------------------------------------------------------------------
# Parser WAD3 (texturas reais dos mapas de CS 1.6)
# ---------------------------------------------------------------------------

def load_wad_textures(wad_paths: list[str], max_textures: int = 200, seed: int = 42) -> list[np.ndarray]:
    """Extrai texturas de parede/chao/caixas (miptex 0x43) dos arquivos WAD3."""
    rng = np.random.default_rng(seed)
    all_entries = []
    priority = (
        "cs_dust.wad", "cstrike.wad", "de_aztec.wad", "cs_office.wad",
        "cs_cbble.wad", "itsitaly.wad", "chateau.wad", "de_vertigo.wad",
        "cs_assault.wad", "de_piranesi.wad", "torntextures.wad",
    )
    ordered = sorted(wad_paths, key=lambda p: (
        priority.index(os.path.basename(p).lower()) if os.path.basename(p).lower() in priority else 999,
        os.path.basename(p).lower(),
    ))
    for wpath in ordered:
        try:
            with open(wpath, "rb") as f:
                data = f.read()
        except OSError:
            continue
        if len(data) < 12:
            continue
        magic, nlumps, diroff = struct.unpack_from("<4sii", data, 0)
        if magic != b"WAD3" or diroff < 12 or diroff + nlumps * 32 > len(data):
            continue
        for i in range(nlumps):
            foff, _dsz, _sz, typ, comp, _pad, raw_name = struct.unpack_from("<iiiBBH16s", data, diroff + i * 32)
            if typ != 0x43 or comp != 0:
                continue
            name = raw_name.split(b"\0")[0].decode("latin1", errors="ignore").upper()
            if not name or any(name.startswith(pref) for pref in _SPECIAL_WAD_PREFIXES):
                continue
            if foff + 40 > len(data):
                continue
            _tname, tw, th, o0, _o1, _o2, o3 = struct.unpack_from("<16s6I", data, foff)
            if tw < 32 or th < 32 or tw > 512 or th > 512:
                continue
            pal_off = foff + o3 + (tw // 8) * (th // 8) + 2
            if pal_off + 256 * 3 > len(data) or foff + o0 + tw * th > len(data):
                continue
            all_entries.append((wpath, foff + o0, pal_off, tw, th))

    if not all_entries:
        return []
    if len(all_entries) > max_textures:
        idx = rng.choice(len(all_entries), size=max_textures, replace=False)
        all_entries = [all_entries[i] for i in sorted(idx)]

    cache_raw: dict[str, bytes] = {}
    textures: list[np.ndarray] = []
    for wpath, pix_off, pal_off, tw, th in all_entries:
        raw = cache_raw.get(wpath)
        if raw is None:
            with open(wpath, "rb") as f:
                raw = f.read()
            cache_raw[wpath] = raw
        pix = np.frombuffer(raw, dtype=np.uint8, count=tw * th, offset=pix_off).reshape(th, tw)
        pal = np.frombuffer(raw, dtype=np.uint8, count=256 * 3, offset=pal_off).reshape(256, 3)
        textures.append(pal[pix][..., ::-1].copy())
    return textures


# ---------------------------------------------------------------------------
# Espaco de cores CIE Lab + extracao de feicoes (Estagio 1 e Estagio 2)
# ---------------------------------------------------------------------------

def lab_hist3d(bgr_or_pixels: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Histograma 3D normalizado em CIE Lab com suavizacao leve."""
    if bgr_or_pixels.ndim == 2:
        lab = cv2.cvtColor(bgr_or_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2Lab).reshape(-1, 3)
    else:
        lab = cv2.cvtColor(bgr_or_pixels, cv2.COLOR_BGR2Lab)
        lab = lab[mask > 0] if mask is not None else lab.reshape(-1, 3)
    b0, b1, b2 = LAB_BINS
    if lab.size == 0:
        return np.full((b0, b1, b2), 1.0 / (b0 * b1 * b2), dtype=np.float32)
    q0 = np.minimum((lab[:, 0].astype(np.int32) * b0) >> 8, b0 - 1)
    q1 = np.minimum((lab[:, 1].astype(np.int32) * b1) >> 8, b1 - 1)
    q2 = np.minimum((lab[:, 2].astype(np.int32) * b2) >> 8, b2 - 1)
    flat = q0 * (b1 * b2) + q1 * b2 + q2
    h = np.bincount(flat, minlength=b0 * b1 * b2).astype(np.float32).reshape(b0, b1, b2)
    for axis in (0, 1, 2):
        h = 0.6 * h + 0.2 * np.roll(h, 1, axis=axis) + 0.2 * np.roll(h, -1, axis=axis)
    h += 1e-4
    h /= h.sum()
    return h


def build_llr_lut(p_fg: np.ndarray, p_bg: np.ndarray, clip: float = 2.5) -> np.ndarray:
    eps = 2e-5
    return np.clip(np.log((p_fg + eps) / (p_bg + eps)).astype(np.float32), -clip, clip)


def apply_llr_luts(bgr: np.ndarray, lut: np.ndarray,
                   team_lut: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Calcula LLR vs mapa e LLR inimigo vs aliado numa unica conversao BGR->Lab."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    b0, b1, b2 = LAB_BINS
    q0 = np.minimum((lab[..., 0].astype(np.int32) * b0) >> 8, b0 - 1)
    q1 = np.minimum((lab[..., 1].astype(np.int32) * b1) >> 8, b1 - 1)
    q2 = np.minimum((lab[..., 2].astype(np.int32) * b2) >> 8, b2 - 1)
    llr = lut[q0, q1, q2]
    tllr = team_lut[q0, q1, q2] if team_lut is not None else None
    return llr, tllr


def extract_features(bgr_or_gray: np.ndarray, llr_map: np.ndarray,
                     team_llr_map: np.ndarray | None = None,
                     cell: int = CELL_SIZE) -> np.ndarray:
    """Extrai mapa de 8 canais por celula (C, Hc, Wc) float32 em ops C++ SIMD:
      0..3: 4 orientacoes exclusivas (0, 90, +45, -45 deg), L2-normalizadas localmente
      4:    LLR de cor do time alvo vs mapa (em ~[-1, 1])
      5:    LLR inimigo vs aliado (0 quando team=='all')
      6:    contraste local de luminancia
      7:    energia de gradiente comprimida
    """
    h, w = bgr_or_gray.shape[:2]
    hc, wc = h // cell, w // cell
    if hc < 2 or wc < 2:
        return np.zeros((N_FEAT_CH, max(1, hc), max(1, wc)), dtype=np.float32)
    h_use, w_use = hc * cell, wc * cell
    if bgr_or_gray.ndim == 3:
        gray_u8 = cv2.cvtColor(bgr_or_gray[:h_use, :w_use], cv2.COLOR_BGR2GRAY)
    else:
        gray_u8 = bgr_or_gray[:h_use, :w_use]
    gray = gray_u8.astype(np.float32) * np.float32(1.0 / 255.0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    ax, ay = np.abs(gx), np.abs(gy)
    mag = ax + ay

    t22 = np.float32(0.41421356)
    is_h = ay <= ax * t22
    is_v = ax <= ay * t22
    is_d = ~(is_h | is_v)
    pos_d = is_d & ((gx * gy) >= 0.0)
    neg_d = is_d & (~pos_d)

    dsize = (wc, hc)
    out = np.empty((N_FEAT_CH, hc, wc), dtype=np.float32)
    out[0] = cv2.resize(mag * is_h, dsize, interpolation=cv2.INTER_AREA)
    out[1] = cv2.resize(mag * is_v, dsize, interpolation=cv2.INTER_AREA)
    out[2] = cv2.resize(mag * pos_d, dsize, interpolation=cv2.INTER_AREA)
    out[3] = cv2.resize(mag * neg_d, dsize, interpolation=cv2.INTER_AREA)

    mag_cell = out[0] + out[1] + out[2] + out[3]
    out[7] = np.minimum(mag_cell * np.float32(3.0), np.float32(1.0))

    energy = out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]
    local_e = cv2.boxFilter(energy, cv2.CV_32F, (3, 3), normalize=True)
    inv_norm = np.float32(1.0) / np.sqrt(local_e + np.float32(1e-4))
    out[:4] = np.minimum(out[:4] * inv_norm[None, :, :], np.float32(1.0))

    out[4] = cv2.resize(llr_map, dsize, interpolation=cv2.INTER_AREA) * np.float32(0.4)
    if team_llr_map is not None:
        out[5] = cv2.resize(team_llr_map, dsize, interpolation=cv2.INTER_AREA) * np.float32(0.4)
    else:
        out[5] = 0.0
    l_cell = cv2.resize(gray, dsize, interpolation=cv2.INTER_AREA)
    l_bg = cv2.boxFilter(l_cell, cv2.CV_32F, (7, 7), normalize=True)
    out[6] = np.clip((l_cell - l_bg) * np.float32(2.5), np.float32(-1.0), np.float32(1.0))
    return out


def extract_stage2_descriptor(crop_bgr: np.ndarray, llr_lut: np.ndarray,
                              team_lut: np.ndarray | None,
                              tpl_cells: tuple[int, int]) -> np.ndarray:
    """Descritor rico para o verificador MLP do Estagio 2:
      - Grade espacial 8 x Hc x Wc (HOG exclusivo + LLR + contraste + borda)
      - 10 estatisticas figura-fundo comparando interior (cabeca/tronco/pernas)
        contra a moldura externa (fundo imediato) + simetria horizontal.
    """
    th, tw = tpl_cells
    h_px, w_px = th * CELL_SIZE, tw * CELL_SIZE
    if crop_bgr.shape[0] != h_px or crop_bgr.shape[1] != w_px:
        crop = cv2.resize(crop_bgr, (w_px, h_px), interpolation=cv2.INTER_LINEAR)
    else:
        crop = crop_bgr
    llr, tllr = apply_llr_luts(crop, llr_lut, team_lut)
    feat = extract_features(crop, llr, tllr, CELL_SIZE)

    # Regioes internas (silhueta) vs anel externo (contexto de fundo)
    ch0, ch1 = 1, max(2, th - 1)
    cw0, cw1 = 2, max(3, tw - 2)
    inner_llr = feat[4, ch0:ch1, cw0:cw1]
    border_mask = np.ones((th, tw), dtype=bool)
    border_mask[ch0:ch1, cw0:cw1] = False
    outer_llr = feat[4][border_mask]

    inner_tllr = feat[5, ch0:ch1, cw0:cw1]
    outer_tllr = feat[5][border_mask]

    # Diferenca de cor Lab entre o centro (tronco) e a moldura de fundo
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab).astype(np.float32) * (1.0 / 255.0)
    iy0, iy1 = h_px // 5, (4 * h_px) // 5
    ix0, ix1 = w_px // 4, (3 * w_px) // 4
    in_lab = lab[iy0:iy1, ix0:ix1].mean(axis=(0, 1))
    b_top = lab[:max(2, h_px // 8), :].reshape(-1, 3)
    b_l = lab[:, :max(2, w_px // 6)].reshape(-1, 3)
    b_r = lab[:, w_px - max(2, w_px // 6):].reshape(-1, 3)
    out_lab = np.vstack([b_top, b_l, b_r]).mean(axis=0)
    fg_bg_dL = float(in_lab[0] - out_lab[0])
    fg_bg_dC = float(math.hypot(in_lab[1] - out_lab[1], in_lab[2] - out_lab[2]))

    # Simetria horizontal da silhueta (bots sao aproximadamente simetricos esquerda/direita)
    edge_map = feat[7, ch0:ch1, :]
    sym = float(np.mean(edge_map * edge_map[:, ::-1]))
    # Concentracao de bordas dentro da silhueta vs fora
    in_edge = float(feat[7, ch0:ch1, cw0:cw1].mean())
    out_edge = float(feat[7][border_mask].mean())

    stats = np.array([
        float(inner_llr.mean()),
        float(np.percentile(inner_llr, 80)),
        float(inner_llr.mean() - outer_llr.mean()),
        float(inner_tllr.mean()),
        float(inner_tllr.mean() - outer_tllr.mean()),
        fg_bg_dL,
        fg_bg_dC * 4.0,
        sym * 3.0,
        in_edge,
        in_edge - out_edge,
    ], dtype=np.float32)
    return np.concatenate([feat.ravel(), stats])


def mlp_forward_batch(X: np.ndarray, W1: np.ndarray, b1: np.ndarray,
                      W2: np.ndarray, b2: float) -> np.ndarray:
    """Forward pass de MLP 2 camadas (ReLU) -> probabilidades sigmoid em [0, 1]."""
    h = np.maximum(0.0, X @ W1 + b1)
    z = np.clip(h @ W2 + b2, -20.0, 20.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


# ---------------------------------------------------------------------------
# Sintese de cenarios CS 1.6 e treinamento (Estagio 1 linear + Estagio 2 MLP)
# ---------------------------------------------------------------------------

def _photometric_jitter(img: np.ndarray, rng: np.random.Generator,
                        gain_lo: float = 0.50, gain_hi: float = 1.32) -> np.ndarray:
    gain = float(rng.uniform(gain_lo, gain_hi))
    gamma = float(rng.uniform(0.80, 1.30))
    out = img.astype(np.float32) * (1.0 / 255.0)
    out = np.power(np.clip(out, 1e-4, 1.0), gamma) * gain
    tint = rng.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
    out = np.clip(out * tint * 255.0, 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.3, 0.8)))
    return out


def _sample_bg_patch(wad_textures: list[np.ndarray], h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    if not wad_textures:
        base = rng.integers(30, 180, size=(1, 1, 3), dtype=np.uint8)
        return np.broadcast_to(base, (h, w, 3)).copy()

    def _tile_one() -> np.ndarray:
        tex = wad_textures[int(rng.integers(0, len(wad_textures)))]
        sc = float(rng.uniform(0.45, 1.5))
        th, tw = max(16, int(tex.shape[0] * sc)), max(16, int(tex.shape[1] * sc))
        res = cv2.resize(tex, (tw, th), interpolation=cv2.INTER_LINEAR)
        tiled = np.tile(res, ((h // th) + 2, (w // tw) + 2, 1))
        y0 = int(rng.integers(0, th))
        x0 = int(rng.integers(0, tw))
        return tiled[y0:y0 + h, x0:x0 + w].copy()

    bg = _tile_one()
    r = rng.random()
    if r < 0.25:
        bg2 = _tile_one()
        split = int(rng.integers(max(4, w // 5), max(5, 4 * w // 5)))
        bg[:, split:] = bg2[:, split:]
    elif r < 0.45:
        bg2 = _tile_one()
        split = int(rng.integers(max(4, h // 5), max(5, 4 * h // 5)))
        bg[split:, :] = bg2[split:, :]
    elif r < 0.70 and h >= 48 and w >= 24:
        bg2 = _tile_one()
        bw = int(rng.integers(max(8, w // 4), max(9, 3 * w // 4)))
        bh = int(rng.integers(max(12, h // 4), max(13, 3 * h // 4)))
        bx = int(rng.integers(0, max(1, w - bw)))
        by = int(rng.integers(0, max(1, h - bh)))
        bg[by:by + bh, bx:bx + bw] = bg2[by:by + bh, bx:bx + bw]
    if rng.random() < 0.35:
        lo = float(rng.uniform(0.4, 0.85))
        hi = float(rng.uniform(0.95, 1.25))
        grad = (np.linspace(lo, hi, w, dtype=np.float32)[None, :, None]
                if rng.random() < 0.5 else np.linspace(lo, hi, h, dtype=np.float32)[:, None, None])
        bg = np.clip(bg.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    return _photometric_jitter(bg, rng, 0.55, 1.25)


def _composite_bot(render_item: dict, bg: np.ndarray, rng: np.random.Generator,
                   upper_only: bool = False, fill_frac: float = 0.96) -> np.ndarray:
    """Compoe o bot 3D sobre um fundo WAD. `fill_frac` < 1 deixa margem de contexto."""
    H, W = bg.shape[:2]
    fg = render_item["bgr"]
    alpha = render_item["alpha"]
    if upper_only:
        cut = max(8, int(fg.shape[0] * 0.62))
        fg = fg[:cut]
        alpha = alpha[:cut]
    sc = float(rng.uniform(0.88, 1.12)) * fill_frac
    nh, nw = max(8, int(round(H * sc))), max(8, int(round(W * sc)))
    fg_r = cv2.resize(fg, (nw, nh), interpolation=cv2.INTER_LINEAR)
    al_r = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_LINEAR)
    fg_r = _photometric_jitter(fg_r, rng, 0.48, 1.32)

    out = bg.copy()
    dx = int(rng.integers(-3, 4))
    dy = int(rng.integers(-3, 4))
    ox = (W - nw) // 2 + dx
    oy = (H - nh) // 2 + dy
    x0, y0 = max(0, ox), max(0, oy)
    x1, y1 = min(W, ox + nw), min(H, oy + nh)
    if x1 <= x0 or y1 <= y0:
        return out
    sx0, sy0 = x0 - ox, y0 - oy
    a = (al_r[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32) * (1.0 / 255.0))
    a = cv2.GaussianBlur(a, (3, 3), 0.5)[..., None]
    patch_fg = fg_r[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32)
    patch_bg = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(patch_fg * a + patch_bg * (1.0 - a), 0, 255).astype(np.uint8)
    return out


def _fit_logreg(X: np.ndarray, y: np.ndarray, reg: float = 0.012, iters: int = 8) -> tuple[np.ndarray, float]:
    """Regressao logistica L2 por Newton-Raphson (IRLS) para o Estagio 1."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    n_pos = max(1.0, float((y > 0.5).sum()))
    n_neg = max(1.0, float((y <= 0.5).sum()))
    sw = np.where(y > 0.5, 0.50 / n_pos, 0.50 / n_neg)

    Xa = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    reg_diag = np.full(d + 1, reg, dtype=np.float64)
    reg_diag[-1] = 1e-6
    theta = np.zeros(d + 1, dtype=np.float64)

    for _ in range(iters):
        z = np.clip(Xa @ theta, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xa.T @ ((p - y) * sw) + reg_diag * theta
        r = np.maximum(p * (1.0 - p), 1e-6) * sw
        H = (Xa.T * r) @ Xa
        H[np.arange(d + 1), np.arange(d + 1)] += reg_diag
        step = np.linalg.solve(H, g)
        theta -= step
        if float(np.max(np.abs(step))) < 1e-4:
            break
    return theta[:-1].astype(np.float32), float(theta[-1])


def _fit_mlp(X: np.ndarray, y: np.ndarray, hidden: int = MLP_HIDDEN,
             reg: float = 4e-3, epochs: int = 110, lr: float = 0.012,
             seed: int = 1337) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Treina MLP 2 camadas (ReLU) com Adam + dropout + peso de classe em NumPy puro."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    n, d = X.shape
    n_pos = max(1.0, float((y > 0.5).sum()))
    n_neg = max(1.0, float((y <= 0.5).sum()))
    # Peso maior nos negativos (0.62) penaliza falsos positivos no mapa
    sw = np.where(y > 0.5, 0.38 / n_pos, 0.62 / n_neg).astype(np.float32) * n

    W1 = (rng.standard_normal((d, hidden)).astype(np.float32)) * math.sqrt(2.0 / d)
    b1 = np.zeros(hidden, dtype=np.float32)
    W2 = (rng.standard_normal(hidden).astype(np.float32)) * math.sqrt(1.0 / hidden)
    b2 = np.float32(0.0)

    params = [W1, b1, W2, np.array([b2], dtype=np.float32)]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    batch = min(256, n)
    t_step = 0

    for ep in range(epochs):
        perm = rng.permutation(n)
        cur_lr = lr * (0.25 if ep > int(epochs * 0.72) else 1.0)
        for s0 in range(0, n, batch):
            idx = perm[s0:s0 + batch]
            xb, yb, wb = X[idx], y[idx], sw[idx]
            nb = len(idx)

            h_pre = xb @ params[0] + params[1]
            h = np.maximum(0.0, h_pre)
            # Dropout leve (15%) na camada oculta p/ generalizar ao OpenGL real
            drop = (rng.random(h.shape) > 0.15).astype(np.float32) * np.float32(1.0 / 0.85)
            h_d = h * drop
            z = np.clip(h_d @ params[2] + params[3][0], -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))

            dz = (p - yb) * (wb / nb)
            gW2 = h_d.T @ dz + reg * params[2]
            gb2 = np.array([float(dz.sum())], dtype=np.float32)
            dh = np.outer(dz, params[2]) * drop * (h_pre > 0.0)
            gW1 = xb.T @ dh + reg * params[0]
            gb1 = dh.sum(axis=0)

            t_step += 1
            b1_c = 1.0 - 0.9 ** t_step
            b2_c = 1.0 - 0.999 ** t_step
            for k, g in enumerate((gW1, gb1, gW2, gb2)):
                m_st[k] = 0.9 * m_st[k] + 0.1 * g
                v_st[k] = 0.999 * v_st[k] + 0.001 * (g * g)
                params[k] -= cur_lr * (m_st[k] / b1_c) / (np.sqrt(v_st[k] / b2_c) + 1e-7)

    return params[0], params[1], params[2], float(params[3][0])


def _mine_stage1_hard_crops(W: np.ndarray, b: float, wad_textures: list[np.ndarray],
                            llr_lut: np.ndarray, team_lut: np.ndarray | None,
                            s1_cells: tuple[int, int], s2_cells: tuple[int, int],
                            rng: np.random.Generator, n_scenes: int = 34,
                            max_crops: int = 750) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Varre cenas sinteticas de mapa SEM bots com o filtro do Estagio 1 e extrai:
      - vetores de feicoes do Estagio 1 (para HNM do Estagio 1)
      - descritores completos do Estagio 2 (para treinar o MLP a rejeitar os FPs do Estagio 1!)
    """
    th, tw = s1_cells
    bh_px, bw_px = th * CELL_SIZE, tw * CELL_SIZE
    h_s1, h_s2 = [], []
    for _ in range(n_scenes):
        scene = _sample_bg_patch(wad_textures, 224, 288, rng)
        # Adiciona 2 caixas/portas extras dentro da cena vazia
        for _ in range(2):
            cw = int(rng.integers(32, 96))
            ch = int(rng.integers(40, 110))
            cx = int(rng.integers(0, 288 - cw))
            cy = int(rng.integers(0, 224 - ch))
            scene[cy:cy + ch, cx:cx + cw] = _sample_bg_patch(wad_textures, ch, cw, rng)
        llr, tllr = apply_llr_luts(scene, llr_lut, team_lut)
        feat = extract_features(scene, llr, tllr, CELL_SIZE)
        smap = None
        for c in range(N_FEAT_CH):
            r = cv2.matchTemplate(feat[c], W[c], cv2.TM_CCORR)
            smap = r if smap is None else (smap + r)
        smap += b
        k = min(22, smap.size)
        flat_idx = np.argpartition(smap.ravel(), -k)[-k:]
        _sh, sw = smap.shape
        for idx in flat_idx:
            ry, rx = divmod(int(idx), sw)
            p1 = feat[:, ry:ry + th, rx:rx + tw]
            if p1.shape != (N_FEAT_CH, th, tw):
                continue
            h_s1.append(p1.ravel())
            # Recorta com margem de contexto para o Estagio 2
            x0 = rx * CELL_SIZE
            y0 = ry * CELL_SIZE
            mx = int(bw_px * S2_CTX_MARGIN)
            my = int(bh_px * S2_CTX_MARGIN)
            cx0, cy0 = max(0, x0 - mx), max(0, y0 - my)
            cx1, cy1 = min(288, x0 + bw_px + mx), min(224, y0 + bh_px + my)
            crop = scene[cy0:cy1, cx0:cx1]
            if crop.shape[0] >= 12 and crop.shape[1] >= 12:
                h_s2.append(extract_stage2_descriptor(crop, llr_lut, team_lut, s2_cells))
    if len(h_s1) > max_crops:
        sel = rng.choice(len(h_s1), size=max_crops, replace=False)
        h_s1 = [h_s1[i] for i in sel]
    if len(h_s2) > max_crops:
        sel = rng.choice(len(h_s2), size=max_crops, replace=False)
        h_s2 = [h_s2[i] for i in sel]
    return h_s1, h_s2


def _mine_stage2_hard_negatives(W_s1: np.ndarray, b_s1: float,
                                W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: float,
                                wad_textures: list[np.ndarray],
                                llr_lut: np.ndarray, team_lut: np.ndarray | None,
                                s1_cells: tuple[int, int], s2_cells: tuple[int, int],
                                rng: np.random.Generator, n_scenes: int = 42,
                                max_hard: int = 600) -> list[np.ndarray]:
    """Executa o pipeline completo (Estagio 1 -> Estagio 2 MLP) em cenas vazias
    e coleta os falsos positivos do proprio MLP (p > 0.25) para uma 2a rodada."""
    _, cand_s2 = _mine_stage1_hard_crops(
        W_s1, b_s1, wad_textures, llr_lut, team_lut, s1_cells, s2_cells,
        rng, n_scenes=n_scenes, max_crops=900,
    )
    if not cand_s2:
        return []
    X = np.vstack(cand_s2)
    probs = mlp_forward_batch(X, W1, b1, W2, b2)
    idx = np.where(probs > 0.22)[0]
    if idx.size == 0:
        return []
    # Ordena dos piores falsos positivos para os menores
    order = idx[np.argsort(probs[idx])[::-1]][:max_hard]
    return [cand_s2[int(i)] for i in order]


def _fingerprint(models: dict[str, str], wads: list[str]) -> str:
    h = hashlib.sha256()
    h.update(f"v{PACK_VERSION}".encode())
    for k in sorted(models):
        st = os.stat(models[k])
        h.update(f"{k}:{st.st_size}:{int(st.st_mtime)}".encode())
    for w in wads[:24]:
        st = os.stat(w)
        h.update(f"{os.path.basename(w)}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def build_or_load_asset_pack(cstrike_dir: str, cache_dir: str | None = None,
                             force_rebuild: bool = False, verbose: bool = True) -> dict:
    """Constroi (ou carrega do cache) o pacote de modelos em 2 estagios a partir dos assets locais."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) necessario para o pacote de assets.")
    models, wads = discover_assets(cstrike_dir)
    if not models:
        raise FileNotFoundError(f"Nenhum modelo de jogador (.mdl) encontrado em {cstrike_dir}\\models\\player")

    fp = _fingerprint(models, wads)
    if cache_dir is None:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"cs16_pack_{fp}.npz")

    if not force_rebuild and os.path.isfile(cache_path):
        data = np.load(cache_path, allow_pickle=False)
        pack = {k: data[k] for k in data.files}
        pack["cache_path"] = cache_path
        pack["cstrike_dir"] = cstrike_dir
        pack["models_found"] = sorted(models.keys())
        pack["n_wads"] = len(wads)
        return pack

    t0 = time.perf_counter()
    if verbose:
        print(f"[csaim] construindo detector 2-estagios a partir dos assets locais em {cstrike_dir} "
              f"({len(models)} modelos .mdl, {len(wads)} .wad)...")

    rng = np.random.default_rng(1337)
    wad_textures = load_wad_textures(wads, max_textures=180, seed=1337)

    # 1. Renderiza vistas 3D de corpo inteiro (sequencias autenticas, sem T-pose!)
    r_stand_h, r_stand_w = S2_FULL_CELLS[0] * CELL_SIZE, S2_FULL_CELLS[1] * CELL_SIZE    # 64 x 32
    r_crouch_h, r_crouch_w = S2_UPPER_CELLS[0] * CELL_SIZE, S2_UPPER_CELLS[1] * CELL_SIZE  # 40 x 32
    s1_fh, s1_fw = S1_FULL_CELLS[0] * CELL_SIZE, S1_FULL_CELLS[1] * CELL_SIZE            # 48 x 24
    s1_uh, s1_uw = S1_UPPER_CELLS[0] * CELL_SIZE, S1_UPPER_CELLS[1] * CELL_SIZE          # 32 x 24

    stand_renders: dict[str, list[dict]] = {}
    crouch_renders: dict[str, list[dict]] = {}
    stand_poses = (("idle1", 0), ("ref_aim_ak47", 0), ("ref_aim_carbine", 0), ("ref_aim_onehanded", 0))
    crouch_poses = (("crouch_idle", 0), ("crouch_aim_ak47", 0), ("crouch_aim_carbine", 0))
    yaws = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)

    for name, mpath in sorted(models.items()):
        mdl = StudioMDL(mpath)
        s_list = []
        for seq_name, fr in stand_poses:
            for yaw in yaws:
                s_list.append(mdl.render(seq_name, fr, yaw, out_h=r_stand_h, out_w=r_stand_w, margin=2.0))
        c_list = []
        for seq_name, fr in crouch_poses:
            for yaw in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
                c_list.append(mdl.render(seq_name, fr, yaw, out_h=r_crouch_h, out_w=r_crouch_w, margin=2.0))
        stand_renders[name] = s_list
        crouch_renders[name] = c_list

    # 2. Offsets exatos das hitboxes de cabeca/peito dos .mdl
    all_stand = [r for lst in stand_renders.values() for r in lst]
    all_crouch = [r for lst in crouch_renders.values() for r in lst]
    head_bias_stand = float(np.median([r["head_uv"][1] for r in all_stand]))
    chest_bias_stand = float(np.median([r["chest_uv"][1] for r in all_stand]))
    head_bias_crouch = float(np.median([r["head_uv"][1] for r in all_crouch]))
    chest_bias_crouch = float(np.median([r["chest_uv"][1] for r in all_crouch]))

    # 3. Densidades CIE Lab de mapas e times
    wad_pix = []
    for tex in wad_textures:
        small = cv2.resize(tex, (32, 32), interpolation=cv2.INTER_AREA)
        for mult in (0.65, 1.0, 1.25):
            wad_pix.append(np.clip(small.astype(np.float32) * mult, 0, 255).astype(np.uint8).reshape(-1, 3))
    p_wad = lab_hist3d(np.vstack(wad_pix)) if wad_pix else lab_hist3d(np.zeros((1, 3), np.uint8))

    def _team_lab_hist(names: tuple[str, ...]) -> np.ndarray:
        pix = []
        for nm in names:
            for r in stand_renders.get(nm, []):
                fg = r["bgr"][r["alpha"] > 128]
                if fg.size == 0:
                    continue
                for mult in (0.55, 0.80, 1.05, 1.30):
                    pix.append(np.clip(fg.astype(np.float32) * mult, 0, 255).astype(np.uint8))
        return lab_hist3d(np.vstack(pix)) if pix else p_wad.copy()

    p_team = {
        "ct": _team_lab_hist(CT_MODELS),
        "t": _team_lab_hist(T_MODELS),
        "all": _team_lab_hist(ALL_MODELS),
    }

    pack_arrays: dict[str, np.ndarray] = {
        "p_wad": p_wad,
        "p_ct": p_team["ct"],
        "p_t": p_team["t"],
        "p_all": p_team["all"],
        "aim_biases": np.array([head_bias_stand, chest_bias_stand,
                                head_bias_crouch, chest_bias_crouch], dtype=np.float32),
    }

    team_groups = {
        "ct": (CT_MODELS, T_MODELS),
        "t": (T_MODELS, CT_MODELS),
        "all": (ALL_MODELS, ()),
    }
    ctx_fill = 1.0 / (1.0 + 2.0 * S2_CTX_MARGIN)  # ~0.78: deixa anel de fundo ao redor do bot no Estagio 2

    for team, (pos_names, opp_names) in team_groups.items():
        llr_lut = build_llr_lut(p_team[team], p_wad)
        opp_key = "t" if team == "ct" else ("ct" if team == "t" else None)
        team_lut = build_llr_lut(p_team[team], p_team[opp_key]) if opp_key else None

        def _s1_feat(img: np.ndarray) -> np.ndarray:
            llr, tllr = apply_llr_luts(img, llr_lut, team_lut)
            return extract_features(img, llr, tllr, CELL_SIZE).ravel()

        def _s2_feat(img: np.ndarray, cells: tuple[int, int]) -> np.ndarray:
            return extract_stage2_descriptor(img, llr_lut, team_lut, cells)

        pos_stand = [r for nm in pos_names for r in stand_renders.get(nm, [])]
        opp_stand = [r for nm in opp_names for r in stand_renders.get(nm, [])]
        pos_crouch = [r for nm in pos_names for r in crouch_renders.get(nm, [])]
        opp_crouch = [r for nm in opp_names for r in crouch_renders.get(nm, [])]

        # ====================================================================
        # RAMO FULL-BODY (em pe)
        # ====================================================================
        # Estagio 1 (propostas rapidas 12x6)
        X1_pos, X1_neg = [], []
        X2_pos, X2_neg = [], []
        for r in pos_stand:
            for rep in range(3):
                bg1 = _sample_bg_patch(wad_textures, s1_fh, s1_fw, rng)
                c1 = _composite_bot(r, bg1, rng, upper_only=False, fill_frac=0.95)
                if rep == 1:
                    c1 = cv2.flip(c1, 1)
                X1_pos.append(_s1_feat(c1))

                bg2 = _sample_bg_patch(wad_textures, r_stand_h, r_stand_w, rng)
                c2 = _composite_bot(r, bg2, rng, upper_only=False, fill_frac=ctx_fill)
                if rep == 1:
                    c2 = cv2.flip(c2, 1)
                X2_pos.append(_s2_feat(c2, S2_FULL_CELLS))

        for _ in range(900):
            X1_neg.append(_s1_feat(_sample_bg_patch(wad_textures, s1_fh, s1_fw, rng)))
            X2_neg.append(_s2_feat(_sample_bg_patch(wad_textures, r_stand_h, r_stand_w, rng), S2_FULL_CELLS))
        for r in opp_stand:
            for rep in range(2):
                bg1 = _sample_bg_patch(wad_textures, s1_fh, s1_fw, rng)
                c1 = _composite_bot(r, bg1, rng, upper_only=False, fill_frac=0.95)
                if rep == 1:
                    c1 = cv2.flip(c1, 1)
                X1_neg.append(_s1_feat(c1))

                bg2 = _sample_bg_patch(wad_textures, r_stand_h, r_stand_w, rng)
                c2 = _composite_bot(r, bg2, rng, upper_only=False, fill_frac=ctx_fill)
                if rep == 1:
                    c2 = cv2.flip(c2, 1)
                X2_neg.append(_s2_feat(c2, S2_FULL_CELLS))

        X1 = np.vstack([X1_pos, X1_neg])
        y1 = np.concatenate([np.ones(len(X1_pos), np.float32), np.zeros(len(X1_neg), np.float32)])
        w1, b1 = _fit_logreg(X1, y1, reg=0.015, iters=7)
        W1 = w1.reshape(N_FEAT_CH, S1_FULL_CELLS[0], S1_FULL_CELLS[1])

        h1, h2 = _mine_stage1_hard_crops(W1, b1, wad_textures, llr_lut, team_lut,
                                         S1_FULL_CELLS, S2_FULL_CELLS, rng, n_scenes=36, max_crops=750)
        if h1:
            X1_h = np.vstack([X1, h1])
            y1_h = np.concatenate([y1, np.zeros(len(h1), np.float32)])
            w1, b1 = _fit_logreg(X1_h, y1_h, reg=0.018, iters=7)
            W1 = w1.reshape(N_FEAT_CH, S1_FULL_CELLS[0], S1_FULL_CELLS[1])

        # Estagio 2 (MLP ReLU + rodada de Hard Negative Mining do proprio MLP!)
        X2_all = np.vstack([X2_pos, X2_neg] + ([h2] if h2 else []))
        y2_all = np.concatenate([
            np.ones(len(X2_pos), np.float32),
            np.zeros(len(X2_neg) + len(h2), np.float32),
        ])
        mW1, mb1, mW2, mb2 = _fit_mlp(X2_all, y2_all, hidden=MLP_HIDDEN, reg=8e-3, epochs=95, seed=101)
        h2_mlp = _mine_stage2_hard_negatives(W1, b1, mW1, mb1, mW2, mb2, wad_textures,
                                             llr_lut, team_lut, S1_FULL_CELLS, S2_FULL_CELLS,
                                             rng, n_scenes=44, max_hard=600)
        if h2_mlp:
            X2_all = np.vstack([X2_all, h2_mlp])
            y2_all = np.concatenate([y2_all, np.zeros(len(h2_mlp), np.float32)])
            mW1, mb1, mW2, mb2 = _fit_mlp(X2_all, y2_all, hidden=MLP_HIDDEN, reg=1e-2, epochs=95, seed=103)

        pack_arrays[f"S1_W_full_{team}"] = W1.astype(np.float32)
        pack_arrays[f"S1_b_full_{team}"] = np.array([b1], dtype=np.float32)
        pack_arrays[f"S2_W1_full_{team}"] = mW1.astype(np.float32)
        pack_arrays[f"S2_b1_full_{team}"] = mb1.astype(np.float32)
        pack_arrays[f"S2_W2_full_{team}"] = mW2.astype(np.float32)
        pack_arrays[f"S2_b2_full_{team}"] = np.array([mb2], dtype=np.float32)

        # ====================================================================
        # RAMO UPPER / AGACHADO (bots agachados ou parcialmente atras de caixas)
        # ====================================================================
        U1_pos, U1_neg = [], []
        U2_pos, U2_neg = [], []
        for r in pos_crouch:
            for rep in range(3):
                bg1 = _sample_bg_patch(wad_textures, s1_uh, s1_uw, rng)
                c1 = _composite_bot(r, bg1, rng, upper_only=False, fill_frac=0.95)
                if rep == 1:
                    c1 = cv2.flip(c1, 1)
                U1_pos.append(_s1_feat(c1))

                bg2 = _sample_bg_patch(wad_textures, r_crouch_h, r_crouch_w, rng)
                c2 = _composite_bot(r, bg2, rng, upper_only=False, fill_frac=ctx_fill)
                if rep == 1:
                    c2 = cv2.flip(c2, 1)
                U2_pos.append(_s2_feat(c2, S2_UPPER_CELLS))
        for r in pos_stand[::2]:
            bg1 = _sample_bg_patch(wad_textures, s1_uh, s1_uw, rng)
            U1_pos.append(_s1_feat(_composite_bot(r, bg1, rng, upper_only=True, fill_frac=0.95)))
            bg2 = _sample_bg_patch(wad_textures, r_crouch_h, r_crouch_w, rng)
            U2_pos.append(_s2_feat(_composite_bot(r, bg2, rng, upper_only=True, fill_frac=ctx_fill), S2_UPPER_CELLS))

        for _ in range(900):
            U1_neg.append(_s1_feat(_sample_bg_patch(wad_textures, s1_uh, s1_uw, rng)))
            U2_neg.append(_s2_feat(_sample_bg_patch(wad_textures, r_crouch_h, r_crouch_w, rng), S2_UPPER_CELLS))
        for r in opp_crouch:
            for rep in range(2):
                bg1 = _sample_bg_patch(wad_textures, s1_uh, s1_uw, rng)
                c1 = _composite_bot(r, bg1, rng, upper_only=False, fill_frac=0.95)
                if rep == 1:
                    c1 = cv2.flip(c1, 1)
                U1_neg.append(_s1_feat(c1))

                bg2 = _sample_bg_patch(wad_textures, r_crouch_h, r_crouch_w, rng)
                c2 = _composite_bot(r, bg2, rng, upper_only=False, fill_frac=ctx_fill)
                if rep == 1:
                    c2 = cv2.flip(c2, 1)
                U2_neg.append(_s2_feat(c2, S2_UPPER_CELLS))

        Xu1 = np.vstack([U1_pos, U1_neg])
        yu1 = np.concatenate([np.ones(len(U1_pos), np.float32), np.zeros(len(U1_neg), np.float32)])
        wu, bu = _fit_logreg(Xu1, yu1, reg=0.015, iters=7)
        Wu = wu.reshape(N_FEAT_CH, S1_UPPER_CELLS[0], S1_UPPER_CELLS[1])

        hu1, hu2 = _mine_stage1_hard_crops(Wu, bu, wad_textures, llr_lut, team_lut,
                                           S1_UPPER_CELLS, S2_UPPER_CELLS, rng, n_scenes=36, max_crops=750)
        if hu1:
            Xu1_h = np.vstack([Xu1, hu1])
            yu1_h = np.concatenate([yu1, np.zeros(len(hu1), np.float32)])
            wu, bu = _fit_logreg(Xu1_h, yu1_h, reg=0.018, iters=7)
            Wu = wu.reshape(N_FEAT_CH, S1_UPPER_CELLS[0], S1_UPPER_CELLS[1])

        Xu2_all = np.vstack([U2_pos, U2_neg] + ([hu2] if hu2 else []))
        yu2_all = np.concatenate([
            np.ones(len(U2_pos), np.float32),
            np.zeros(len(U2_neg) + len(hu2), np.float32),
        ])
        uW1, ub1, uW2, ub2 = _fit_mlp(Xu2_all, yu2_all, hidden=MLP_HIDDEN, reg=8e-3, epochs=95, seed=202)
        hu2_mlp = _mine_stage2_hard_negatives(Wu, bu, uW1, ub1, uW2, ub2, wad_textures,
                                              llr_lut, team_lut, S1_UPPER_CELLS, S2_UPPER_CELLS,
                                              rng, n_scenes=44, max_hard=600)
        if hu2_mlp:
            Xu2_all = np.vstack([Xu2_all, hu2_mlp])
            yu2_all = np.concatenate([yu2_all, np.zeros(len(hu2_mlp), np.float32)])
            uW1, ub1, uW2, ub2 = _fit_mlp(Xu2_all, yu2_all, hidden=MLP_HIDDEN, reg=1e-2, epochs=95, seed=204)

        pack_arrays[f"S1_W_upper_{team}"] = Wu.astype(np.float32)
        pack_arrays[f"S1_b_upper_{team}"] = np.array([bu], dtype=np.float32)
        pack_arrays[f"S2_W1_upper_{team}"] = uW1.astype(np.float32)
        pack_arrays[f"S2_b1_upper_{team}"] = ub1.astype(np.float32)
        pack_arrays[f"S2_W2_upper_{team}"] = uW2.astype(np.float32)
        pack_arrays[f"S2_b2_upper_{team}"] = np.array([ub2], dtype=np.float32)

    np.savez_compressed(cache_path, **pack_arrays)
    dt = time.perf_counter() - t0
    if verbose:
        print(f"[csaim] pacote 2-estagios pronto em {dt:.2f}s (cache: {cache_path}) | "
              f"hitboxes MDL: head={head_bias_stand:.2f}/{head_bias_crouch:.2f}, "
              f"chest={chest_bias_stand:.2f}/{chest_bias_crouch:.2f}")

    pack = dict(pack_arrays)
    pack["cache_path"] = cache_path
    pack["cstrike_dir"] = cstrike_dir
    pack["models_found"] = sorted(models.keys())
    pack["n_wads"] = len(wads)
    return pack


# ---------------------------------------------------------------------------
# Classificador dedicado CT vs T treinado nos modelos 3D `.mdl` (usado com YOLO)
# ---------------------------------------------------------------------------

TEAM_PACK_VERSION = 1


def extract_team_descriptor(crop_bgr: np.ndarray, team_lut: np.ndarray) -> np.ndarray:
    """Extrai descritor compacto (170 dims) para classificar CT vs T num recorte de pessoa.

    Divide o corpo em 3 zonas anatomicas (cabeca/ombros, tronco/bracos, pernas/calca)
    ignorando as bordas laterais de fundo, combinando histogramas Lab/HSV + LLR dos `.mdl`
    + contrastes verticais (ex.: capacete claro GSG9, calca camuflada clara Terror,
    camisa verde + calca caqui Leet, branco total Arctic).
    """
    crop = cv2.resize(crop_bgr, (32, 64), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    tllr, _ = apply_llr_luts(crop, team_lut, None)

    zones = (
        (slice(2, 18), slice(6, 26)),    # cabeca / ombros
        (slice(16, 38), slice(5, 27)),   # tronco / bracos
        (slice(36, 60), slice(5, 27)),   # pernas / calca
    )
    parts: list[np.ndarray] = []
    zone_l_means = []
    zone_s_means = []
    for ys, xs in zones:
        zl = lab[ys, xs].reshape(-1, 3)
        zh = hsv[ys, xs].reshape(-1, 3)
        zr = tllr[ys, xs].ravel()
        n = max(1.0, float(zl.shape[0]))
        # Histogramas marginais CIE Lab: 8 bins L, 12 bins a, 12 bins b
        hL = np.bincount(np.minimum((zl[:, 0].astype(np.int32) * 8) >> 8, 7), minlength=8).astype(np.float32) / n
        ha = np.bincount(np.minimum((zl[:, 1].astype(np.int32) * 12) >> 8, 11), minlength=12).astype(np.float32) / n
        hb = np.bincount(np.minimum((zl[:, 2].astype(np.int32) * 12) >> 8, 11), minlength=12).astype(np.float32) / n
        # Histogramas HSV: 12 bins H (ponderado por S para ignorar cinzas) + 6 bins S
        s_w = zh[:, 1].astype(np.float32) * (1.0 / 255.0)
        hH = np.bincount(np.minimum((zh[:, 0].astype(np.int32) * 12) // 180, 11),
                         weights=s_w, minlength=12).astype(np.float32) / (float(s_w.sum()) + 1.0)
        hS = np.bincount(np.minimum((zh[:, 1].astype(np.int32) * 6) >> 8, 5), minlength=6).astype(np.float32) / n
        # Resumo do LLR CT-vs-T dos .mdl na zona
        q_llr = np.array([
            float(zr.mean()),
            float(np.percentile(zr, 25)),
            float(np.percentile(zr, 50)),
            float(np.percentile(zr, 75)),
            float(np.percentile(zr, 90)),
        ], dtype=np.float32) * np.float32(0.4)
        parts.extend([hL, ha, hb, hH, hS, q_llr])
        zone_l_means.append(float(zl[:, 0].mean()) / 255.0)
        zone_s_means.append(float(zh[:, 1].mean()) / 255.0)

    # 5 estatisticas globais entre zonas (contraste vertical de brilho e saturacao)
    cross = np.array([
        zone_l_means[0] - zone_l_means[1],
        zone_l_means[1] - zone_l_means[2],
        zone_l_means[0] - zone_l_means[2],
        zone_s_means[1] - zone_s_means[2],
        float(np.mean(zone_l_means)),
    ], dtype=np.float32)
    parts.append(cross)
    return np.concatenate(parts).astype(np.float32)


def build_or_load_team_pack(cstrike_dir: str, cache_dir: str | None = None,
                            force_rebuild: bool = False, verbose: bool = True) -> dict:
    """Treina (ou carrega em ~5 ms) o classificador CT vs T e hitboxes a partir dos `.mdl` locais."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) necessario para o pacote de time.")
    models, wads = discover_assets(cstrike_dir)
    if not models:
        raise FileNotFoundError(f"Nenhum modelo de jogador (.mdl) encontrado em {cstrike_dir}\\models\\player")

    h = hashlib.sha256()
    h.update(f"team_v{TEAM_PACK_VERSION}".encode())
    for k in sorted(models):
        st = os.stat(models[k])
        h.update(f"{k}:{st.st_size}:{int(st.st_mtime)}".encode())
    fp = h.hexdigest()[:16]

    if cache_dir is None:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"cs16_team_{fp}.npz")

    if not force_rebuild and os.path.isfile(cache_path):
        data = np.load(cache_path, allow_pickle=False)
        pack = {k: data[k] for k in data.files}
        pack["cache_path"] = cache_path
        pack["cstrike_dir"] = cstrike_dir
        pack["models_found"] = sorted(models.keys())
        return pack

    t0 = time.perf_counter()
    if verbose:
        print(f"[csaim] treinando classificador CT vs T a partir dos {len(models)} modelos .mdl locais...")

    rng = np.random.default_rng(2026)
    wad_textures = load_wad_textures(wads, max_textures=120, seed=2026)

    stand_poses = (("idle1", 0), ("ref_aim_ak47", 0), ("ref_aim_carbine", 0), ("ref_aim_onehanded", 0))
    crouch_poses = (("crouch_idle", 0), ("crouch_aim_ak47", 0))
    yaws = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0)

    ct_renders, t_renders = [], []
    ct_crouch, t_crouch = [], []
    for name, mpath in sorted(models.items()):
        mdl = StudioMDL(mpath)
        s_dst = ct_renders if name in CT_MODELS else t_renders
        c_dst = ct_crouch if name in CT_MODELS else t_crouch
        for seq_name, fr in stand_poses:
            for yaw in yaws:
                s_dst.append(mdl.render(seq_name, fr, yaw, out_h=64, out_w=32, margin=2.0))
        for seq_name, fr in crouch_poses:
            for yaw in yaws[::2]:
                c_dst.append(mdl.render(seq_name, fr, yaw, out_h=48, out_w=32, margin=2.0))

    # Hitboxes exatas de cabeca/peito dos .mdl
    all_s = ct_renders + t_renders
    all_c = ct_crouch + t_crouch
    aim_biases = np.array([
        float(np.median([r["head_uv"][1] for r in all_s])),
        float(np.median([r["chest_uv"][1] for r in all_s])),
        float(np.median([r["head_uv"][1] for r in all_c])),
        float(np.median([r["chest_uv"][1] for r in all_c])),
    ], dtype=np.float32)

    # Densidades Lab CT vs T com variacao de iluminacao do GoldSrc
    def _pix_hist(renders: list[dict]) -> np.ndarray:
        pix = []
        for r in renders[::2]:
            fg = r["bgr"][r["alpha"] > 128]
            if fg.size == 0:
                continue
            for mult in (0.45, 0.70, 0.95, 1.20, 1.40):
                pix.append(np.clip(fg.astype(np.float32) * mult, 0, 255).astype(np.uint8))
        return lab_hist3d(np.vstack(pix))

    p_ct = _pix_hist(ct_renders + ct_crouch)
    p_t = _pix_hist(t_renders + t_crouch)
    team_lut = build_llr_lut(p_ct, p_t, clip=2.5)

    # Gera dataset balanceado de recortes (em pe, agachados e parcialmente ocluidos)
    X_list, y_list = [], []
    for label, s_list, c_list in ((1.0, ct_renders, ct_crouch), (0.0, t_renders, t_crouch)):
        for r in s_list:
            for rep in range(3):
                bg = _sample_bg_patch(wad_textures, 64, 32, rng)
                comp = _composite_bot(r, bg, rng, upper_only=(rep == 2), fill_frac=0.94)
                if rep == 1:
                    comp = cv2.flip(comp, 1)
                X_list.append(extract_team_descriptor(comp, team_lut))
                y_list.append(label)
        for r in c_list:
            for rep in range(2):
                bg = _sample_bg_patch(wad_textures, 64, 32, rng)
                comp = _composite_bot(r, bg, rng, upper_only=False, fill_frac=0.92)
                if rep == 1:
                    comp = cv2.flip(comp, 1)
                X_list.append(extract_team_descriptor(comp, team_lut))
                y_list.append(label)

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.float32)
    W1, b1, W2, b2 = _fit_mlp(X, y, hidden=36, reg=3e-3, epochs=130, lr=0.012, seed=777)

    # Mede acuracia de treino apenas p/ log informativo
    preds = mlp_forward_batch(X, W1, b1, W2, b2)
    acc = float(((preds >= 0.5) == (y >= 0.5)).mean()) * 100.0

    arrays = {
        "team_lut": team_lut.astype(np.float32),
        "aim_biases": aim_biases,
        "W1": W1.astype(np.float32),
        "b1": b1.astype(np.float32),
        "W2": W2.astype(np.float32),
        "b2": np.array([b2], dtype=np.float32),
    }
    np.savez_compressed(cache_path, **arrays)
    dt = time.perf_counter() - t0
    if verbose:
        print(f"[csaim] classificador CT vs T pronto em {dt:.2f}s (acc={acc:.1f}%, cache={cache_path})")

    pack = dict(arrays)
    pack["cache_path"] = cache_path
    pack["cstrike_dir"] = cstrike_dir
    pack["models_found"] = sorted(models.keys())
    return pack


def classify_team_crops(crops_bgr: list[np.ndarray], team_pack: dict) -> np.ndarray:
    """Retorna probabilidade P(CT) em [0, 1] para cada recorte de pessoa."""
    if not crops_bgr:
        return np.empty(0, dtype=np.float32)
    tlut = team_pack["team_lut"]
    X = np.vstack([extract_team_descriptor(c, tlut) for c in crops_bgr])
    return mlp_forward_batch(X, team_pack["W1"], team_pack["b1"], team_pack["W2"], float(team_pack["b2"][0]))

