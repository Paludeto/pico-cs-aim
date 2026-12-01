"""Deteccao inteligente de bots no CS 1.6 em 2 estagios usando assets locais (.mdl + .wad).

Substitui a calibracao manual de cor HSV e o absdiff ingenuo por um pipeline
multi-pista em tempo real (~50-90 Hz em CPU, apenas NumPy + OpenCV):

  1. MASCARA DE HUD E VIEWMODEL: ignora radar, killfeed, barra inferior de HUD
     e a arma/maos em primeira pessoa.
  2. ESTAGIO 1 (PROPOSTAS MULTI-ESCALA): varre a imagem com filtros lineares
     compactos (12x6 em pe e 8x6 agachado/parcial) usando HOG exclusivo de 4
     orientacoes + LLR de cor CIE Lab adaptada online ao mapa + LLR inimigo vs
     aliado, gerando ~20 propostas candidatas em poucos milissegundos.
  3. ESTAGIO 2 (VERIFICADOR NAO-LINEAR MLP ReLU): recorta cada proposta na
     resolucao original com margem de contexto (figura vs fundo) e avalia uma
     rede MLP de 2 camadas treinada nos `.mdl` 3D e nos hard negatives das
     texturas `.wad`, devolvendo probabilidade calibrada em [0, 1].
  4. MOVIMENTO COMPENSADO POR CAMERA: `cv2.phaseCorrelate` alinha o quadro
     anterior e suprime giros rapidos — usado apenas como reforco de confianca.
  5. LOCK TEMPORAL + HITBOXES `.mdl`: compensa o lock pelo giro da camera,
     exige confirmacao para alvos novos e mira na hitbox real de cabeca/peito.

Sem alvo confiavel, `detect()` devolve None -> o __main__ envia MEAS invalido e
o firmware congela a saida (failsafe de 100 ms).
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from . import assets_cs as A


class CSConfig:
    """Parametros ajustaveis do detector (serializaveis em JSON)."""

    def __init__(self, **kw):
        self.team = str(kw.get("team", "all")).lower()             # "all" | "ct" | "t"
        if self.team not in ("all", "ct", "t"):
            self.team = "all"
        self.aim_mode = str(kw.get("aim_mode", "chest")).lower()   # "chest" | "head"
        if self.aim_mode not in ("chest", "head"):
            self.aim_mode = "chest"
        self.aim_bias_override = kw.get("aim_bias_override", None) # float ou None (usa hitbox .mdl)
        self.priority = str(kw.get("priority", "nearest")).lower() # "nearest" (mais perto do jogador) | "crosshair"
        if self.priority not in ("nearest", "crosshair"):
            self.priority = "nearest"
        self.assets_dir = str(kw.get("assets_dir", ""))

        # Backend de deteccao: "auto" (usa YOLO em GPU se instalado, senao HOG+MLP), "yolo" ou "hog"
        self.detector = str(kw.get("detector", "auto")).lower()
        if self.detector not in ("auto", "yolo", "hog"):
            self.detector = "auto"
        self.yolo_model = str(kw.get("yolo_model", "auto"))
        self.yolo_imgsz = int(kw.get("yolo_imgsz", 640))
        self.yolo_conf = float(kw.get("yolo_conf", 0.42))
        self.yolo_sustain_conf = float(kw.get("yolo_sustain_conf", 0.25))
        self.team_thresh = float(kw.get("team_thresh", 0.45))

        # Limiares de probabilidade do verificador MLP (Estagio 2 do modo HOG, 0..1)
        self.score_thresh = float(kw.get("score_thresh", 0.72))
        self.sustain_thresh = float(kw.get("sustain_thresh", 0.45))
        self.use_upper = bool(kw.get("use_upper", True))

        # Movimento compensado por camera (bonus moderado na probabilidade)
        self.use_motion = bool(kw.get("use_motion", True))
        self.motion_thresh = int(kw.get("motion_thresh", 16))
        self.motion_boost = float(kw.get("motion_boost", 0.14))

        # Mascara de HUD/arma e adaptacao online ao mapa atual
        self.mask_hud = bool(kw.get("mask_hud", True))
        self.left_hand = bool(kw.get("left_hand", False))
        self.online_bg = bool(kw.get("online_bg", True))

        # Geometria da busca (alturas de bot em pixels e raio opcional ao redor da mira)
        self.min_bot_h = int(kw.get("min_bot_h", 46))
        self.max_bot_h = int(kw.get("max_bot_h", 250))
        self.max_dist = float(kw.get("max_dist", 0.0))             # px do centro; 0 = sem limite

        # Rastreamento temporal, confirmacao e suavizacao para o PID
        self.confirm_frames = int(kw.get("confirm_frames", 2))
        self.lock_radius = float(kw.get("lock_radius", 85.0))
        self.lock_bonus = float(kw.get("lock_bonus", 0.25))
        self.lock_timeout = float(kw.get("lock_timeout", 0.22))
        self.smooth_alpha = float(kw.get("smooth_alpha", 0.58))

    def to_dict(self):
        return {k: getattr(self, k) for k in (
            "detector", "yolo_model", "yolo_imgsz", "yolo_conf", "yolo_sustain_conf", "team_thresh",
            "team", "aim_mode", "aim_bias_override", "priority", "assets_dir",
            "score_thresh", "sustain_thresh", "use_upper",
            "use_motion", "motion_thresh", "motion_boost",
            "mask_hud", "left_hand", "online_bg",
            "min_bot_h", "max_bot_h", "max_dist",
            "confirm_frames", "lock_radius", "lock_bonus", "lock_timeout", "smooth_alpha")}

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "CSConfig":
        with open(path) as f:
            return cls(**json.load(f))


class Candidate:
    __slots__ = ("aim", "bbox", "score", "raw_score", "kind", "motion", "rank")

    def __init__(self, aim, bbox, score: float, kind: str, motion: float = 0.0):
        self.aim = aim            # (x, y) ponto de mira, em pixels da imagem
        self.bbox = bbox          # (x, y, w, h)
        self.score = score        # probabilidade verificada [0..1] (+ bonus mov)
        self.raw_score = score
        self.kind = kind          # "full" | "upper"
        self.motion = motion
        self.rank = 0.0


def build_hud_mask(h: int, w: int, left_hand: bool = False) -> np.ndarray:
    """Retorna mascara uint8 (255 = area jogavel, 0 = HUD/arma em primeira pessoa)."""
    mask = np.full((h, w), 255, dtype=np.uint8)
    mask[int(h * 0.88):, :] = 0
    mask[:int(h * 0.22), :int(w * 0.17)] = 0
    mask[:int(h * 0.16), int(w * 0.78):] = 0
    if not left_hand:
        gun_poly = np.array([
            [int(w * 0.56), h],
            [int(w * 0.62), int(h * 0.72)],
            [int(w * 0.78), int(h * 0.63)],
            [w, int(h * 0.65)],
            [w, h],
        ], dtype=np.int32)
    else:
        gun_poly = np.array([
            [0, h],
            [0, int(h * 0.65)],
            [int(w * 0.22), int(h * 0.63)],
            [int(w * 0.38), int(h * 0.72)],
            [int(w * 0.44), h],
        ], dtype=np.int32)
    cv2.fillConvexPoly(mask, gun_poly, 0)
    return mask


def _nms_boxes(items: list, iou_thresh: float = 0.38, contain_thresh: float = 0.72,
               prefer_full: bool = False) -> list:
    """NMS generico sobre lista de objetos com atributos `.bbox` e `.score`.

    Quando `prefer_full=True`, prefere caixas de corpo inteiro maiores sobre
    sub-recortes pequenos internos (evita que um recorte 46px no tronco apague
    a deteccao valida de 130px do bot inteiro).
    """
    if len(items) <= 1:
        return items
    if prefer_full:
        items.sort(
            key=lambda c: c.score + (0.06 if c.kind == "full" else 0.0)
            + min(0.08, 0.04 * max(0.0, math.log2(max(1.0, c.bbox[3]) / 48.0))),
            reverse=True,
        )
    else:
        items.sort(key=lambda c: c.score, reverse=True)
    kept = []
    for c in items:
        x1, y1, w1, h1 = c.bbox
        a1 = w1 * h1
        suppressed = False
        for k in kept:
            x2, y2, w2, h2 = k.bbox
            a2 = w2 * h2
            ix0, iy0 = max(x1, x2), max(y1, y2)
            ix1, iy1 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if inter <= 0.0:
                continue
            union = a1 + a2 - inter
            if (inter / max(union, 1.0)) > iou_thresh:
                suppressed = True
                break
            # Contencao: so suprime `c` se `c` for menor/igual e estiver dentro de `k`
            if a1 <= a2 * 1.15 and (inter / max(a1, 1.0)) > contain_thresh:
                suppressed = True
                break
        if not suppressed:
            kept.append(c)
    return kept


class CSDetector:
    """Detector em 2 estagios para CS 1.6 baseado em assets locais (.mdl + .wad)."""

    def __init__(self, cfg: CSConfig, pack: dict | None = None,
                 force_rebuild: bool = False, verbose: bool = True):
        if cv2 is None:
            raise RuntimeError("OpenCV (cv2) nao encontrado. Instale: pip install -r host/requirements.txt")
        self.cfg = cfg
        if pack is None:
            cdir = A.find_cstrike_dir(cfg.assets_dir)
            if cdir is None:
                raise RuntimeError(
                    "Assets locais do CS 1.6 nao encontrados (esperado models/player/*.mdl em "
                    "~/cs16/cstrike). Informe --assets CAMINHO\\cstrike."
                )
            cfg.assets_dir = cdir
            pack = A.build_or_load_asset_pack(cdir, force_rebuild=force_rebuild, verbose=verbose)
        self.pack = pack
        self.aim_biases = tuple(float(v) for v in pack["aim_biases"])  # (head_s, chest_s, head_c, chest_c)

        self._p_wad = pack["p_wad"].astype(np.float32)
        self._p_bg_ema = self._p_wad.copy()
        self._bg_frame_idx = 0
        self._lut_team = ""
        self._llr_lut: np.ndarray | None = None
        self._team_lut: np.ndarray | None = None
        self._rebuild_luts()

        self._prev_small: np.ndarray | None = None
        self._prev_sig: np.ndarray | None = None
        self._motion_small: np.ndarray | None = None
        self._cam_shift = (0.0, 0.0)
        self._cam_resp = 0.0
        self._hud_cache: tuple[tuple[int, int, bool], np.ndarray] | None = None

        self._lock_aim: tuple[float, float] | None = None
        self._lock_bbox: tuple[float, float, float, float] | None = None
        self._lock_vel = (0.0, 0.0)
        self._lock_t = -1e9
        self._pending_aim: tuple[float, float] | None = None
        self._pending_hits = 0

        self.dbg_cands: list[Candidate] = []
        self.dbg_motion_small: np.ndarray | None = None
        self.dbg_last_ms = 0.0
        self.dbg_cam_shift = (0.0, 0.0)

    def _rebuild_luts(self):
        team = self.cfg.team
        p_fg = self.pack[f"p_{team}"].astype(np.float32)
        p_bg = (0.65 * self._p_bg_ema + 0.35 * self._p_wad) if self.cfg.online_bg else self._p_wad
        self._llr_lut = A.build_llr_lut(p_fg, p_bg)
        opp = "t" if team == "ct" else ("ct" if team == "t" else None)
        self._team_lut = A.build_llr_lut(p_fg, self.pack[f"p_{opp}"].astype(np.float32)) if opp else None
        self._lut_team = team

    def set_team(self, team: str):
        team = team.lower()
        if team not in ("all", "ct", "t"):
            return
        self.cfg.team = team
        self._rebuild_luts()
        self.reset_lock()

    def reset_lock(self):
        self._lock_aim = None
        self._lock_bbox = None
        self._lock_vel = (0.0, 0.0)
        self._pending_aim = None
        self._pending_hits = 0

    def _get_hud_mask(self, h: int, w: int) -> np.ndarray | None:
        if not self.cfg.mask_hud:
            return None
        key = (h, w, self.cfg.left_hand)
        if self._hud_cache is None or self._hud_cache[0] != key:
            self._hud_cache = (key, build_hud_mask(h, w, self.cfg.left_hand))
        return self._hud_cache[1]

    def _aim_point(self, bbox: tuple[float, float, float, float], kind: str) -> tuple[float, float]:
        x, y, w, h = bbox
        if self.cfg.aim_bias_override is not None:
            bias = float(self.cfg.aim_bias_override)
        elif kind == "full":
            bias = self.aim_biases[0] if self.cfg.aim_mode == "head" else self.aim_biases[1]
        else:
            bias = self.aim_biases[2] if self.cfg.aim_mode == "head" else self.aim_biases[3]
        return (x + 0.5 * w, y + bias * h)

    # ---- movimento compensado por camera (160x120) -------------------------
    def _update_motion_and_bg(self, bgr: np.ndarray, hud_mask: np.ndarray | None):
        h, w = bgr.shape[:2]
        sw, sh = 160, 120
        small_bgr = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)

        if self.cfg.online_bg and (self._bg_frame_idx % 4 == 0):
            sm_mask = cv2.resize(hud_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) if hud_mask is not None else None
            p_cur = A.lab_hist3d(small_bgr, sm_mask)
            self._p_bg_ema = 0.85 * self._p_bg_ema + 0.15 * p_cur
            self._rebuild_luts()
        elif self._lut_team != self.cfg.team:
            self._rebuild_luts()
        self._bg_frame_idx += 1

        if not self.cfg.use_motion:
            self._motion_small = None
            self.dbg_motion_small = None
            self._cam_shift = (0.0, 0.0)
            self._cam_resp = 0.0
            return

        small_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        sig = small_gray[::8, ::8]
        if self._prev_sig is not None and np.array_equal(sig, self._prev_sig):
            return
        self._prev_sig = sig.copy()

        cur_f = small_gray.astype(np.float32)
        if self._prev_small is None or self._prev_small.shape != cur_f.shape:
            self._prev_small = cur_f
            self._motion_small = None
            self.dbg_motion_small = None
            return

        (dx_s, dy_s), resp = cv2.phaseCorrelate(self._prev_small, cur_f)
        self._cam_resp = float(resp)
        self._cam_shift = (float(dx_s * w / sw), float(dy_s * h / sh))
        self.dbg_cam_shift = self._cam_shift

        if resp < 0.25 or math.hypot(dx_s, dy_s) > 10.0:
            self._motion_small = None
            self.dbg_motion_small = None
            self._prev_small = cur_f
            return

        M = np.array([[1.0, 0.0, dx_s], [0.0, 1.0, dy_s]], dtype=np.float32)
        warped = cv2.warpAffine(self._prev_small, M, (sw, sh), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        diff = np.abs(cur_f - warped)
        gx = cv2.Sobel(cur_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(cur_f, cv2.CV_32F, 0, 1, ksize=3)
        res = diff - 0.22 * np.sqrt(gx * gx + gy * gy)
        mm = (res > float(self.cfg.motion_thresh)).astype(np.uint8) * 255
        if hud_mask is not None:
            sm_mask = cv2.resize(hud_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
            mm = cv2.bitwise_and(mm, sm_mask)
        pad_x = min(sw // 4, int(math.ceil(abs(dx_s))) + 2)
        pad_y = min(sh // 4, int(math.ceil(abs(dy_s))) + 2)
        mm[:pad_y, :] = 0
        mm[sh - pad_y:, :] = 0
        mm[:, :pad_x] = 0
        mm[:, sw - pad_x:] = 0

        self._motion_small = mm
        self.dbg_motion_small = mm
        self._prev_small = cur_f

    def _motion_fraction(self, bbox: tuple[float, float, float, float], h_img: int, w_img: int) -> float:
        if self._motion_small is None:
            return 0.0
        sh, sw = self._motion_small.shape
        x, y, bw, bh = bbox
        x0 = max(0, int(x * sw / w_img))
        y0 = max(0, int(y * sh / h_img))
        x1 = min(sw, max(x0 + 1, int((x + bw) * sw / w_img)))
        y1 = min(sh, max(y0 + 1, int((y + bh) * sh / h_img)))
        patch = self._motion_small[y0:y1, x0:x1]
        return float(np.count_nonzero(patch)) / max(1, patch.size)

    # ---- Estagio 1: gerador rapido de propostas ----------------------------
    def _propose_scale(self, roi_gray: np.ndarray, roi_llr: np.ndarray,
                       roi_tllr: np.ndarray | None,
                       ox: int, oy: int, scale: float,
                       W_full: np.ndarray, b_full: float,
                       W_upper: np.ndarray | None, b_upper: float,
                       hud_mask: np.ndarray | None,
                       h_img: int, w_img: int,
                       out_full: list[Candidate], out_upper: list[Candidate]):
        rh, rw = roi_gray.shape[:2]
        sh = int(round(rh * scale))
        sw = int(round(rw * scale))
        min_h_px = A.S1_UPPER_CELLS[0] * A.CELL_SIZE if W_upper is not None else A.S1_FULL_CELLS[0] * A.CELL_SIZE
        if sh < min_h_px + 4 or sw < A.S1_FULL_CELLS[1] * A.CELL_SIZE + 4:
            return
        interp = cv2.INTER_LINEAR if scale > 1.0 else cv2.INTER_AREA
        resized_g = cv2.resize(roi_gray, (sw, sh), interpolation=interp) if abs(scale - 1.0) > 1e-3 else roi_gray
        feat = A.extract_features(resized_g, roi_llr, roi_tllr, A.CELL_SIZE)
        _, hc, wc = feat.shape

        inv_s = 1.0 / scale
        specs = [("full", W_full, b_full, A.S1_FULL_CELLS, out_full)]
        if W_upper is not None:
            specs.append(("upper", W_upper, b_upper, A.S1_UPPER_CELLS, out_upper))

        for kind, W, bias, (th, tw), dst in specs:
            if hc < th or wc < tw:
                continue
            smap = None
            for c in range(A.N_FEAT_CH):
                r = cv2.matchTemplate(feat[c], W[c], cv2.TM_CCORR)
                smap = r if smap is None else (smap + r)
            smap += bias
            # Pega os 8 maiores picos locais acima de -1.2 por escala (alta revocacao p/ Estagio 2)
            dil = cv2.dilate(smap, np.ones((3, 3), dtype=np.uint8))
            ys, xs = np.where((smap >= -1.2) & (smap >= dil - 1e-6))
            if ys.size == 0:
                continue
            vals = smap[ys, xs]
            # Limita a 4 picos por escala para que todas as escalas (perto e longe) cheguem ao Estagio 2
            if ys.size > 4:
                top = np.argpartition(vals, -4)[-4:]
                ys, xs, vals = ys[top], xs[top], vals[top]

            box_w = tw * A.CELL_SIZE * inv_s
            box_h = th * A.CELL_SIZE * inv_s
            for cy_c, cx_c, sc in zip(ys, xs, vals):
                bx = ox + cx_c * A.CELL_SIZE * inv_s
                by = oy + cy_c * A.CELL_SIZE * inv_s
                mx = int(min(w_img - 1, max(0, bx + 0.5 * box_w)))
                my = int(min(h_img - 1, max(0, by + 0.45 * box_h)))
                if hud_mask is not None and hud_mask[my, mx] == 0:
                    continue
                dst.append(Candidate((mx, my), (bx, by, box_w, box_h), float(sc), kind))

    # ---- Estagio 2: verificador MLP ReLU em lote sobre recortes nativos ----
    def _verify_proposals(self, bgr: np.ndarray, proposals: list[Candidate],
                          kind: str, team: str, max_eval: int = 20) -> list[Candidate]:
        if not proposals:
            return []
        # No Estagio 1, nao suprime por contencao (caixa pequena nao pode apagar bot grande antes do MLP)
        proposals = _nms_boxes(proposals, iou_thresh=0.48, contain_thresh=1.01)[:max_eval]
        h_img, w_img = bgr.shape[:2]
        cells = A.S2_FULL_CELLS if kind == "full" else A.S2_UPPER_CELLS
        feats = []
        valid_props = []
        for p in proposals:
            bx, by, bw, bh = p.bbox
            mx = bw * A.S2_CTX_MARGIN
            my = bh * A.S2_CTX_MARGIN
            x0 = max(0, int(round(bx - mx)))
            y0 = max(0, int(round(by - my)))
            x1 = min(w_img, int(round(bx + bw + mx)))
            y1 = min(h_img, int(round(by + bh + my)))
            if x1 - x0 < 10 or y1 - y0 < 12:
                continue
            crop = bgr[y0:y1, x0:x1]
            feats.append(A.extract_stage2_descriptor(crop, self._llr_lut, self._team_lut, cells))
            valid_props.append(p)
        if not feats:
            return []

        X = np.vstack(feats)
        W1 = self.pack[f"S2_W1_{kind}_{team}"]
        b1 = self.pack[f"S2_b1_{kind}_{team}"]
        W2 = self.pack[f"S2_W2_{kind}_{team}"]
        b2 = float(self.pack[f"S2_b2_{kind}_{team}"][0])
        probs = A.mlp_forward_batch(X, W1, b1, W2, b2)

        out: list[Candidate] = []
        for p, prob in zip(valid_props, probs):
            pr = float(prob)
            mfrac = self._motion_fraction(p.bbox, h_img, w_img) if self.cfg.use_motion else 0.0
            boosted = min(1.0, pr + (self.cfg.motion_boost * min(1.0, mfrac / 0.25) if mfrac >= 0.08 else 0.0))
            aim = self._aim_point(p.bbox, kind)
            c = Candidate(aim, p.bbox, boosted, kind, mfrac)
            c.raw_score = pr
            out.append(c)
        return out

    # ---- deteccao principal -------------------------------------------------
    def detect(self, bgr: np.ndarray, center: tuple[float, float], now: float | None = None):
        """Devolve (aim_x, aim_y) em pixels da imagem, ou None."""
        t0 = time.perf_counter()
        if now is None:
            now = t0
        bgr = np.ascontiguousarray(bgr[..., :3])
        h_img, w_img = bgr.shape[:2]
        cx, cy = float(center[0]), float(center[1])
        hud_mask = self._get_hud_mask(h_img, w_img)

        self._update_motion_and_bg(bgr, hud_mask)

        team = self.cfg.team
        W_full = self.pack[f"S1_W_full_{team}"]
        b_full = float(self.pack[f"S1_b_full_{team}"][0])
        W_upper = self.pack[f"S1_W_upper_{team}"] if self.cfg.use_upper else None
        b_upper = float(self.pack[f"S1_b_upper_{team}"][0]) if self.cfg.use_upper else 0.0

        y_max = int(h_img * 0.90) if self.cfg.mask_hud else h_img
        if self.cfg.max_dist and self.cfg.max_dist > 0:
            r_pad = int(self.cfg.max_dist + self.cfg.max_bot_h * 0.55)
            rx0 = max(0, int(cx - r_pad))
            ry0 = max(0, int(cy - r_pad))
            rx1 = min(w_img, int(cx + r_pad))
            ry1 = min(y_max, int(cy + r_pad))
        else:
            rx0, ry0, rx1, ry1 = 0, 0, w_img, y_max
        roi_bgr = bgr[ry0:ry1, rx0:rx1]
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        # LLR de cor Lab calculado UMA UNICA VEZ por quadro (em <= 320px de largura -> ~0.9 ms!)
        rh0, rw0 = roi_bgr.shape[:2]
        c_scale = min(1.0, 320.0 / max(1, rw0))
        cw = max(16, int(round(rw0 * c_scale)))
        ch = max(16, int(round(rh0 * c_scale)))
        small_color = cv2.resize(roi_bgr, (cw, ch), interpolation=cv2.INTER_AREA) if c_scale < 0.99 else roi_bgr
        roi_llr, roi_tllr = A.apply_llr_luts(small_color, self._llr_lut, self._team_lut)

        # Piramide compacta do Estagio 1 (canonico = 48 px -> escalas muito menores!)
        s1_full_h = float(A.S1_FULL_CELLS[0] * A.CELL_SIZE)  # 48 px
        min_h = max(36, int(self.cfg.min_bot_h))
        max_h = max(min_h + 16, int(self.cfg.max_bot_h))
        bot_heights = []
        bh = float(min_h)
        while bh <= max_h * 1.05:
            bot_heights.append(bh)
            bh *= 1.38

        props_full: list[Candidate] = []
        props_upper: list[Candidate] = []
        for target_h in bot_heights:
            scale = s1_full_h / target_h
            # Bots muito distantes (scale > 0.72): varre faixa central do horizonte
            if scale > 0.72:
                band_w = int(w_img * 0.56)
                band_h = int(h_img * 0.46)
                bx0 = max(rx0, int(cx - band_w // 2))
                by0 = max(ry0, int(cy - band_h // 2))
                bx1 = min(rx1, bx0 + band_w)
                by1 = min(ry1, by0 + band_h)
                sub_g = roi_gray[by0 - ry0:by1 - ry0, bx0 - rx0:bx1 - rx0]
                lx0 = int((bx0 - rx0) * cw / max(1, rw0))
                ly0 = int((by0 - ry0) * ch / max(1, rh0))
                lx1 = max(lx0 + 2, int((bx1 - rx0) * cw / max(1, rw0)))
                ly1 = max(ly0 + 2, int((by1 - ry0) * ch / max(1, rh0)))
                sub_llr = roi_llr[ly0:ly1, lx0:lx1]
                sub_tllr = roi_tllr[ly0:ly1, lx0:lx1] if roi_tllr is not None else None
                self._propose_scale(sub_g, sub_llr, sub_tllr, bx0, by0, scale,
                                    W_full, b_full, W_upper, b_upper, hud_mask, h_img, w_img,
                                    props_full, props_upper)
            else:
                self._propose_scale(roi_gray, roi_llr, roi_tllr, rx0, ry0, scale,
                                    W_full, b_full, W_upper, b_upper, hud_mask, h_img, w_img,
                                    props_full, props_upper)

        # Injeta tambem uma proposta na posicao prevista do alvo travado (mantem o lock firme!)
        has_lock = self._lock_aim is not None and (now - self._lock_t) <= self.cfg.lock_timeout
        pred_lock = None
        if has_lock and self._lock_aim is not None and self._lock_bbox is not None:
            dt = max(0.0, min(0.1, now - self._lock_t))
            cdx, cdy = self._cam_shift
            pred_lock = (
                self._lock_aim[0] + cdx + self._lock_vel[0] * dt,
                self._lock_aim[1] + cdy + self._lock_vel[1] * dt,
            )
            lx, ly, lw, lh = self._lock_bbox
            pb = (lx + cdx + self._lock_vel[0] * dt, ly + cdy + self._lock_vel[1] * dt, lw, lh)
            if lh / max(1.0, lw) > 1.55:
                props_full.append(Candidate(pred_lock, pb, 10.0, "full"))
            elif self.cfg.use_upper:
                props_upper.append(Candidate(pred_lock, pb, 10.0, "upper"))
        else:
            self._lock_aim = None
            self._lock_bbox = None
            self._lock_vel = (0.0, 0.0)

        # Estagio 2: verificacao nao-linear MLP ReLU sobre as melhores propostas de todas as escalas
        verified = self._verify_proposals(bgr, props_full, "full", team, max_eval=20)
        if self.cfg.use_upper:
            verified += self._verify_proposals(bgr, props_upper, "upper", team, max_eval=16)
        cands = _nms_boxes(verified, iou_thresh=0.35, contain_thresh=0.68, prefer_full=True)

        best: Candidate | None = None
        best_rank = -1e18
        best_is_lock = False
        diag = max(1.0, math.hypot(w_img, h_img))

        kept_cands: list[Candidate] = []
        for c in cands:
            dist = math.hypot(c.aim[0] - cx, c.aim[1] - cy)
            if self.cfg.max_dist and dist > self.cfg.max_dist:
                continue
            near_lock = (pred_lock is not None and
                         math.hypot(c.aim[0] - pred_lock[0], c.aim[1] - pred_lock[1]) <= self.cfg.lock_radius)
            min_needed = self.cfg.sustain_thresh if near_lock else self.cfg.score_thresh
            if c.score < min_needed:
                continue
            kept_cands.append(c)
            if self.cfg.priority == "nearest":
                # Altura aparente da caixa ~ 1 / distancia 3D do jogador
                bw, bh = c.bbox[2], c.bbox[3]
                eff_h = (bh * 1.45 if (bh / max(1.0, bw)) < 1.55 else bh) / max(1.0, h_img)
                rank = 2.2 * eff_h + 0.45 * c.score - 0.15 * (dist / diag) + (self.cfg.lock_bonus if near_lock else 0.0)
            else:
                rank = c.score - 0.55 * (dist / diag) + (self.cfg.lock_bonus if near_lock else 0.0)
            c.rank = rank
            if rank > best_rank:
                best = c
                best_rank = rank
                best_is_lock = near_lock

        self.dbg_cands = kept_cands
        self.dbg_last_ms = (time.perf_counter() - t0) * 1000.0

        if best is None:
            self._pending_hits = max(0, self._pending_hits - 1)
            return None

        if not best_is_lock:
            strong_instant = best.score >= min(0.96, self.cfg.score_thresh + 0.22)
            if self.cfg.confirm_frames > 1 and not strong_instant:
                if (self._pending_aim is not None and
                        math.hypot(best.aim[0] - self._pending_aim[0],
                                   best.aim[1] - self._pending_aim[1]) <= self.cfg.lock_radius):
                    self._pending_hits += 1
                else:
                    self._pending_hits = 1
                self._pending_aim = best.aim
                if self._pending_hits < self.cfg.confirm_frames:
                    return None
            self._lock_aim = best.aim
            self._lock_bbox = best.bbox
            self._lock_vel = (0.0, 0.0)
            self._lock_t = now
            self._pending_hits = 0
            return best.aim

        dt = max(1e-3, now - self._lock_t)
        a = max(0.15, min(1.0, self.cfg.smooth_alpha))
        px, py = pred_lock if pred_lock is not None else self._lock_aim
        sx = a * best.aim[0] + (1.0 - a) * px
        sy = a * best.aim[1] + (1.0 - a) * py
        vx = (sx - px) / dt
        vy = (sy - py) / dt
        self._lock_vel = (0.4 * self._lock_vel[0] + 0.6 * vx, 0.4 * self._lock_vel[1] + 0.6 * vy)
        self._lock_aim = (sx, sy)
        self._lock_bbox = best.bbox
        self._lock_t = now
        return self._lock_aim

    # ---- overlay de depuracao ----------------------------------------------
    def draw(self, bgr: np.ndarray, center: tuple[float, float], chosen):
        img = np.ascontiguousarray(bgr[..., :3]).copy()
        h, w = img.shape[:2]
        cx, cy = int(center[0]), int(center[1])
        cv2.drawMarker(img, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 18, 1)
        if self.cfg.max_dist and self.cfg.max_dist > 0:
            cv2.circle(img, (cx, cy), int(self.cfg.max_dist), (90, 90, 90), 1)
        if self.cfg.mask_hud:
            cv2.line(img, (0, int(h * 0.88)), (w, int(h * 0.88)), (60, 60, 60), 1)

        for c in self.dbg_cands:
            x, y, bw, bh = [int(round(v)) for v in c.bbox]
            col = (0, 215, 255) if c.kind == "full" else (255, 190, 0)
            cv2.rectangle(img, (x, y), (x + bw, y + bh), col, 2)
            lbl = f"{c.kind[0].upper()} {int(round(c.score * 100))}%" + ("*" if c.motion >= 0.08 else "")
            cv2.putText(img, lbl, (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        if chosen is not None:
            ax, ay = int(round(chosen[0])), int(round(chosen[1]))
            cv2.circle(img, (ax, ay), 6, (0, 0, 255), 2)
            cv2.line(img, (cx, cy), (ax, ay), (0, 0, 255), 1)

        txt = (f"team={self.cfg.team.upper()} aim={self.cfg.aim_mode} thr={self.cfg.score_thresh:.2f} "
               f"mov={'on' if self.cfg.use_motion else 'off'} cands={len(self.dbg_cands)} "
               f"{self.dbg_last_ms:.1f}ms")
        cv2.rectangle(img, (0, 0), (min(w, 500), 26), (15, 15, 15), -1)
        cv2.putText(img, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        return img


def create_detector(cfg: CSConfig, force_rebuild: bool = False, verbose: bool = True):
    """Instancia o melhor detector disponivel: YOLO11-Pose GPU + `.mdl` CT/T ou fallback HOG+MLP."""
    want = cfg.detector.lower()
    if want in ("auto", "yolo"):
        from .yolo_cs import YOLOCSDetector, yolo_available
        if yolo_available():
            return YOLOCSDetector(cfg, force_rebuild=force_rebuild, verbose=verbose)
        if want == "yolo":
            raise RuntimeError("ultralytics/torch nao instalado neste ambiente; use --detector hog ou instale ultralytics.")
    return CSDetector(cfg, force_rebuild=force_rebuild, verbose=verbose)
