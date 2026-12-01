"""Detector GPU de bots para CS 1.6 combinando YOLO11 (CUDA) com os assets locais (.mdl/.wad).

Suporta automaticamente dois modos de pesos YOLO:
  1. **Modelo nativo CS 1.6 (`cs16_yolo11s.pt`, padrao quando presente no cache):**
     fine-tuning de `yolo11s.pt` com backbone COCO congelado (`freeze=10`) sobre
     os 8 modelos 3D `.mdl` + 23 `.wad` locais, com saida direta 2 classes
     (`0: ct`, `1: t`) em ~6-8 ms na RTX 4070 Ti SUPER (>100 Hz) e hitboxes
     exatas de cabeca/peito extraidas dos `.mdl`.
  2. **Modelo generico COCO (`yolo11s-pose.pt` / `yolo11s.pt`):**
     detecta classe `person` + keypoints de cabeca/ombros, e classifica CT vs T
     usando o classificador de 3 zonas anatomicas treinado nos `.mdl` locais.

Em ambos os modos: mascara automatica de HUD/viewmodel + compensacao de giro de
camera (`phaseCorrelate`) para manter o lock estavel durante a atuacao do PID.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from . import assets_cs as A
from .detect_cs import Candidate, CSConfig, build_hud_mask


def yolo_available() -> bool:
    try:
        import ultralytics  # noqa: F401
        return True
    except Exception:
        return False


def _default_weights_dir() -> str:
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
    os.makedirs(d, exist_ok=True)
    return d


def resolve_yolo_weights(requested: str) -> str:
    """Resolve qual arquivo `.pt` carregar. Em 'auto', prefere `cs16_yolo11s.pt` se existir."""
    cache_dir = _default_weights_dir()
    if not requested or requested.lower() == "auto":
        custom = os.path.join(cache_dir, "cs16_yolo11s.pt")
        if os.path.isfile(custom):
            return custom
        return os.path.join(cache_dir, "yolo11s-pose.pt")
    if os.path.isabs(requested) or os.path.isfile(requested):
        return requested
    return os.path.join(cache_dir, requested)


class YOLOCSDetector:
    """Detector CS 1.6 em GPU (YOLO11 nativo CT/T ou COCO Pose + classificador `.mdl`)."""

    def __init__(self, cfg: CSConfig, team_pack: dict | None = None,
                 force_rebuild: bool = False, verbose: bool = True):
        if cv2 is None:
            raise RuntimeError("OpenCV (cv2) nao encontrado.")
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics/torch nao encontrado. Instale ou use --detector hog."
            ) from exc

        self.cfg = cfg
        self._torch = torch
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        weights = resolve_yolo_weights(cfg.yolo_model)
        if verbose:
            print(f"[csaim] carregando {os.path.basename(weights)} em {self.device} (imgsz={cfg.yolo_imgsz})...")
        self.model = YOLO(weights)
        names = getattr(self.model, "names", {}) or {}
        norm_names = {int(k): str(v).lower() for k, v in names.items()}
        self.is_cs16_native = (norm_names.get(0) == "ct" and norm_names.get(1) == "t")
        self.is_pose = (getattr(self.model, "task", "") == "pose") or ("pose" in os.path.basename(weights).lower())
        self.model_label = os.path.splitext(os.path.basename(weights))[0]

        # Carrega hitboxes (e classificador CT/T caso use modelo COCO generico)
        if team_pack is None:
            cdir = A.find_cstrike_dir(cfg.assets_dir)
            if cdir is not None:
                cfg.assets_dir = cdir
                if not self.is_cs16_native:
                    team_pack = A.build_or_load_team_pack(cdir, force_rebuild=force_rebuild, verbose=verbose)
                else:
                    # Se o cache de time ja existe, aproveita os offsets exatos de hitbox sem retreinar
                    try:
                        team_pack = A.build_or_load_team_pack(cdir, force_rebuild=False, verbose=False)
                    except Exception:
                        team_pack = None
        self.team_pack = team_pack
        if team_pack is not None:
            self.aim_biases = tuple(float(v) for v in team_pack["aim_biases"])
        else:
            self.aim_biases = (0.16, 0.28, 0.17, 0.31)

        # Warmup na GPU para eliminar latencia no 1o quadro
        dummy = np.zeros((cfg.yolo_imgsz, cfg.yolo_imgsz, 3), dtype=np.uint8)
        pred_cls = [0, 1] if self.is_cs16_native else [0]
        self.model.predict(
            dummy, imgsz=cfg.yolo_imgsz, conf=0.25, classes=pred_cls,
            device=self.device, verbose=False,
        )

        # Estado auxiliar (HUD, compensacao de camera p/ lock, suavizacao)
        self._hud_cache: tuple[tuple[int, int, bool], np.ndarray] | None = None
        self._prev_small: np.ndarray | None = None
        self._prev_sig: np.ndarray | None = None
        self._cam_shift = (0.0, 0.0)
        self._lock_aim: tuple[float, float] | None = None
        self._lock_vel = (0.0, 0.0)
        self._lock_t = -1e9
        self._pending_aim: tuple[float, float] | None = None
        self._pending_hits = 0

        # Buffers de depuracao para `--show`
        self.dbg_cands: list[Candidate] = []
        self.dbg_rejected: list[tuple[tuple[float, float, float, float], str, float]] = []
        self.dbg_motion_small = None
        self.dbg_last_ms = 0.0
        self.dbg_cam_shift = (0.0, 0.0)

    def set_team(self, team: str):
        team = team.lower()
        if team in ("all", "ct", "t"):
            self.cfg.team = team
            self.reset_lock()

    def reset_lock(self):
        self._lock_aim = None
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

    def _update_cam_shift(self, bgr: np.ndarray):
        """Estima giro de camera em ~0.15 ms (usado apenas p/ prever posicao do lock)."""
        h, w = bgr.shape[:2]
        sw, sh = 160, 120
        sg = cv2.cvtColor(cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        sig = sg[::8, ::8]
        if self._prev_sig is not None and np.array_equal(sig, self._prev_sig):
            return
        self._prev_sig = sig.copy()
        cur_f = sg.astype(np.float32)
        if self._prev_small is None or self._prev_small.shape != cur_f.shape:
            self._prev_small = cur_f
            self._cam_shift = (0.0, 0.0)
            return
        (dx_s, dy_s), resp = cv2.phaseCorrelate(self._prev_small, cur_f)
        self._prev_small = cur_f
        if resp >= 0.25 and math.hypot(dx_s, dy_s) <= 22.0:
            self._cam_shift = (float(dx_s * w / sw), float(dy_s * h / sh))
        else:
            self._cam_shift = (0.0, 0.0)
        self.dbg_cam_shift = self._cam_shift

    def _aim_from_pose_or_mdl(self, bbox: tuple[float, float, float, float],
                              kpts_xy: np.ndarray | None,
                              kpts_conf: np.ndarray | None) -> tuple[float, float]:
        x, y, bw, bh = bbox
        if self.cfg.aim_bias_override is not None:
            return (x + 0.5 * bw, y + float(self.cfg.aim_bias_override) * bh)

        if kpts_xy is not None and kpts_conf is not None and len(kpts_conf) >= 7:
            if self.cfg.aim_mode == "head":
                head_idx = [i for i in range(5) if kpts_conf[i] >= 0.40 and kpts_xy[i, 0] > 0 and kpts_xy[i, 1] > 0]
                if head_idx:
                    pts = kpts_xy[head_idx]
                    ws = kpts_conf[head_idx]
                    hx = float(np.average(pts[:, 0], weights=ws))
                    hy = float(np.average(pts[:, 1], weights=ws))
                    if x - 8 <= hx <= x + bw + 8 and y - 8 <= hy <= y + bh * 0.55:
                        return (hx, hy)
            else:
                if kpts_conf[5] >= 0.40 and kpts_conf[6] >= 0.40:
                    sx = 0.5 * float(kpts_xy[5, 0] + kpts_xy[6, 0])
                    sy = 0.5 * float(kpts_xy[5, 1] + kpts_xy[6, 1]) + 0.06 * bh
                    if x <= sx <= x + bw and y <= sy <= y + bh:
                        return (sx, sy)

        # Hitboxes reais dos `.mdl` (identifica agachado pela razao altura/largura)
        is_crouch = (bh / max(1.0, bw)) < 1.55
        if self.cfg.aim_mode == "head":
            bias = self.aim_biases[2] if is_crouch else self.aim_biases[0]
        else:
            bias = self.aim_biases[3] if is_crouch else self.aim_biases[1]
        return (x + 0.5 * bw, y + bias * bh)

    def _is_viewmodel_or_hud(self, bbox: tuple[float, float, float, float],
                             hud_mask: np.ndarray | None, h_img: int, w_img: int) -> bool:
        if hud_mask is None:
            return False
        x, y, bw, bh = bbox
        if (y + bh) >= h_img * 0.96 and bh > h_img * 0.28 and (
            x > w_img * 0.45 if not self.cfg.left_hand else x + bw < w_img * 0.55
        ):
            return True
        mx = int(min(w_img - 1, max(0, x + 0.5 * bw)))
        my = int(min(h_img - 1, max(0, y + 0.45 * bh)))
        return hud_mask[my, mx] == 0

    def detect(self, bgr: np.ndarray, center: tuple[float, float], now: float | None = None):
        """Devolve (aim_x, aim_y) em pixels da imagem, ou None."""
        t0 = time.perf_counter()
        if now is None:
            now = t0
        bgr = np.ascontiguousarray(bgr[..., :3])
        h_img, w_img = bgr.shape[:2]
        cx, cy = float(center[0]), float(center[1])
        hud_mask = self._get_hud_mask(h_img, w_img)
        self._update_cam_shift(bgr)

        inp = bgr
        if self.cfg.mask_hud:
            inp = bgr.copy()
            inp[int(h_img * 0.89):, :] = 0

        has_lock = self._lock_aim is not None and (now - self._lock_t) <= self.cfg.lock_timeout
        pred_lock = None
        if has_lock and self._lock_aim is not None:
            dt = max(0.0, min(0.1, now - self._lock_t))
            pred_lock = (
                self._lock_aim[0] + self._cam_shift[0] + self._lock_vel[0] * dt,
                self._lock_aim[1] + self._cam_shift[1] + self._lock_vel[1] * dt,
            )
        else:
            self._lock_aim = None
            self._lock_vel = (0.0, 0.0)

        conf_min = min(self.cfg.yolo_conf, self.cfg.yolo_sustain_conf) if has_lock else self.cfg.yolo_conf
        pred_cls = [0, 1] if self.is_cs16_native else [0]
        res = self.model.predict(
            inp, imgsz=self.cfg.yolo_imgsz, conf=max(0.15, conf_min),
            iou=0.45, classes=pred_cls, device=self.device, verbose=False,
            # NMS agnostico: sem ele o MESMO bot sai como `t` e `ct` (caixas
            # sobrepostas de classes diferentes) e o filtro de time aceita a fantasma.
            agnostic_nms=True,
        )[0]

        has_boxes = res.boxes is not None and len(res.boxes) > 0
        boxes_xyxy = res.boxes.xyxy.cpu().numpy() if has_boxes else np.empty((0, 4))
        confs = res.boxes.conf.cpu().numpy() if has_boxes else np.empty(0)
        cls_ids = res.boxes.cls.cpu().numpy().astype(np.int32) if has_boxes else np.empty(0, dtype=np.int32)
        k_xy = res.keypoints.xy.cpu().numpy() if (self.is_pose and res.keypoints is not None and res.keypoints.xy is not None) else None
        k_cf = res.keypoints.conf.cpu().numpy() if (self.is_pose and res.keypoints is not None and res.keypoints.conf is not None) else None

        raw_items = []
        crops = []
        for idx in range(len(boxes_xyxy)):
            x0, y0, x1, y1 = [float(v) for v in boxes_xyxy[idx]]
            bw, bh = x1 - x0, y1 - y0
            if bw < 10 or bh < 18 or bh > h_img * 0.92:
                continue
            bbox = (x0, y0, bw, bh)
            if self._is_viewmodel_or_hud(bbox, hud_mask, h_img, w_img):
                continue
            if not self.is_cs16_native:
                ix0, iy0 = max(0, int(round(x0))), max(0, int(round(y0)))
                ix1, iy1 = min(w_img, int(round(x1))), min(h_img, int(round(y1)))
                if ix1 - ix0 < 6 or iy1 - iy0 < 10:
                    continue
                crops.append(bgr[iy0:iy1, ix0:ix1])
            kp_x = k_xy[idx] if (k_xy is not None and idx < len(k_xy)) else None
            kp_c = k_cf[idx] if (k_cf is not None and idx < len(k_cf)) else None
            raw_items.append((bbox, float(confs[idx]), int(cls_ids[idx]), kp_x, kp_c))

        if self.is_cs16_native:
            p_cts = [1.0 if cid == 0 else 0.0 for _, _, cid, _, _ in raw_items]
        elif crops and self.team_pack is not None:
            p_cts = [float(v) for v in A.classify_team_crops(crops, self.team_pack)]
        else:
            p_cts = [0.5] * len(raw_items)

        cands: list[Candidate] = []
        rejected = []
        diag = max(1.0, math.hypot(w_img, h_img))
        best: Candidate | None = None
        best_rank = -1e18
        best_is_lock = False

        for (bbox, conf, _cid, kp_x, kp_c), p_ct_f in zip(raw_items, p_cts):
            pred_team = "ct" if p_ct_f >= 0.5 else "t"
            aim = self._aim_from_pose_or_mdl(bbox, kp_x, kp_c)
            dist = math.hypot(aim[0] - cx, aim[1] - cy)
            if self.cfg.max_dist and dist > self.cfg.max_dist:
                continue

            if self.cfg.team == "ct" and p_ct_f < self.cfg.team_thresh:
                rejected.append((bbox, "T", conf if self.is_cs16_native else (1.0 - p_ct_f)))
                continue
            if self.cfg.team == "t" and (1.0 - p_ct_f) < self.cfg.team_thresh:
                rejected.append((bbox, "CT", conf if self.is_cs16_native else p_ct_f))
                continue

            near_lock = (pred_lock is not None and
                         math.hypot(aim[0] - pred_lock[0], aim[1] - pred_lock[1]) <= self.cfg.lock_radius)
            min_conf = self.cfg.yolo_sustain_conf if near_lock else self.cfg.yolo_conf
            if conf < min_conf:
                continue

            c = Candidate(aim, bbox, conf, pred_team, p_ct_f)
            c.raw_score = conf
            if self.cfg.priority == "nearest":
                # Em perspectiva, altura aparente do bot na tela e inversamente proporcional a distancia 3D
                bw_c, bh_c = bbox[2], bbox[3]
                eff_h = (bh_c * 1.45 if (bh_c / max(1.0, bw_c)) < 1.55 else bh_c) / max(1.0, h_img)
                rank = 2.2 * eff_h + 0.45 * conf - 0.15 * (dist / diag) + (self.cfg.lock_bonus if near_lock else 0.0)
            else:
                rank = conf - 0.65 * (dist / diag) + (self.cfg.lock_bonus if near_lock else 0.0)
            c.rank = rank
            cands.append(c)
            if rank > best_rank:
                best = c
                best_rank = rank
                best_is_lock = near_lock

        self.dbg_cands = cands
        self.dbg_rejected = rejected
        self.dbg_last_ms = (time.perf_counter() - t0) * 1000.0

        if best is None:
            self._pending_hits = max(0, self._pending_hits - 1)
            return None

        if not best_is_lock:
            strong_instant = best.score >= min(0.88, self.cfg.yolo_conf + 0.16)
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
            self._lock_vel = (0.0, 0.0)
            self._lock_t = now
            self._pending_hits = 0
            return best.aim

        dt = max(1e-3, now - self._lock_t)
        a = max(0.20, min(1.0, self.cfg.smooth_alpha))
        px, py = pred_lock if pred_lock is not None else self._lock_aim
        sx = a * best.aim[0] + (1.0 - a) * px
        sy = a * best.aim[1] + (1.0 - a) * py
        vx = (sx - px) / dt
        vy = (sy - py) / dt
        self._lock_vel = (0.4 * self._lock_vel[0] + 0.6 * vx, 0.4 * self._lock_vel[1] + 0.6 * vy)
        self._lock_aim = (sx, sy)
        self._lock_t = now
        return self._lock_aim

    def draw(self, bgr: np.ndarray, center: tuple[float, float], chosen):
        img = np.ascontiguousarray(bgr[..., :3]).copy()
        h, w = img.shape[:2]
        cx, cy = int(center[0]), int(center[1])
        cv2.drawMarker(img, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 18, 1)
        if self.cfg.max_dist and self.cfg.max_dist > 0:
            cv2.circle(img, (cx, cy), int(self.cfg.max_dist), (90, 90, 90), 1)
        if self.cfg.mask_hud:
            cv2.line(img, (0, int(h * 0.89)), (w, int(h * 0.89)), (60, 60, 60), 1)

        for (bx, by, bw, bh), tlbl, tp in self.dbg_rejected:
            x, y, wi, hi = int(round(bx)), int(round(by)), int(round(bw)), int(round(bh))
            cv2.rectangle(img, (x, y), (x + wi, y + hi), (130, 130, 130), 1)
            cv2.putText(img, f"{tlbl} {int(round(tp * 100))}% (skip)", (x, max(14, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)

        for c in self.dbg_cands:
            x, y, bw, bh = [int(round(v)) for v in c.bbox]
            col = (255, 200, 40) if c.kind == "ct" else (40, 140, 255)
            cv2.rectangle(img, (x, y), (x + bw, y + bh), col, 2)
            if self.is_cs16_native:
                lbl = f"{c.kind.upper()} {int(round(c.score * 100))}%"
            else:
                tprob = c.motion if c.kind == "ct" else (1.0 - c.motion)
                lbl = f"{c.kind.upper()} {int(round(c.score * 100))}% (t:{int(round(tprob * 100))}%)"
            cv2.putText(img, lbl, (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        if chosen is not None:
            ax, ay = int(round(chosen[0])), int(round(chosen[1]))
            cv2.circle(img, (ax, ay), 6, (0, 0, 255), 2)
            cv2.line(img, (cx, cy), (ax, ay), (0, 0, 255), 1)

        dev = "GPU" if self.device != "cpu" else "CPU"
        txt = (f"{self.model_label}({dev}) team={self.cfg.team.upper()} aim={self.cfg.aim_mode} "
               f"conf={self.cfg.yolo_conf:.2f} cands={len(self.dbg_cands)} {self.dbg_last_ms:.1f}ms")
        cv2.rectangle(img, (0, 0), (min(w, 600), 26), (15, 15, 15), -1)
        cv2.putText(img, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        return img
