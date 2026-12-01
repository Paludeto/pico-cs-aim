"""Treino automatico (fine-tuning GPU) de YOLO11s para CS 1.6 usando os assets locais.

Gera um dataset sintetico rico a partir dos 8 modelos 3D `.mdl` (classes `0: ct`
e `1: t`) e das texturas reais dos mapas `.wad` (incluindo portas escuras,
pilares, caixas, sombras, neblina/distancia, bots agachados, parcialmente atras
de caixas e ~30% de cenas vazias negativas) e faz fine-tuning de `yolo11s.pt`
com **backbone COCO congelado (`freeze=10`)** para preservar a generalizacao 3D
do COCO (zero falsos positivos em arquitetura real) enquanto adapta a cabeca
especificamente para os modelos low-poly CT e T do CS 1.6.

Uso direto:
  python -m csaim.train_yolo_cs
  python -m csaim.train_yolo_cs --images 1000 --epochs 22
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import tempfile
import time

import cv2
import numpy as np

from . import assets_cs as A


DEFAULT_OUT_NAME = "cs16_yolo11s.pt"


def default_cs16_weights_path() -> str:
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, DEFAULT_OUT_NAME)


def _make_rich_cs_background(wad_textures: list[np.ndarray], h: int, w: int,
                             rng: np.random.Generator) -> np.ndarray:
    """Cria fundo variado estilo mapa CS 1.6 com piso, paredes, ceu, caixas,
    portas escuras e pilares verticais (principais distratores 3D reais)."""
    bg = A._sample_bg_patch(wad_textures, h, w, rng)
    # Horizonte (ceu/teto em cima, chao embaixo) em ~55% das cenas
    if rng.random() < 0.55:
        horiz = int(rng.integers(int(h * 0.25), int(h * 0.65)))
        floor = A._sample_bg_patch(wad_textures, h - horiz, w, rng)
        bg[horiz:, :] = floor
        if rng.random() < 0.45:
            sky_h = int(rng.integers(int(h * 0.12), max(int(h * 0.14), horiz)))
            sky_col = rng.integers(140, 235, size=(1, 1, 3), dtype=np.uint8)
            grad = np.linspace(0.85, 1.12, sky_h, dtype=np.float32)[:, None, None]
            bg[:sky_h, :] = np.clip(sky_col.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    # Adiciona 2-5 caixas/paredes/pilares retangulares
    n_boxes = int(rng.integers(2, 6))
    for _ in range(n_boxes):
        bw = int(rng.integers(36, int(w * 0.38)))
        bh = int(rng.integers(48, int(h * 0.58)))
        bx = int(rng.integers(0, max(1, w - bw)))
        by = int(rng.integers(0, max(1, h - bh)))
        bg[by:by + bh, bx:bx + bw] = A._sample_bg_patch(wad_textures, bh, bw, rng)

    # Adiciona 1-3 portas/tuneis/sombras verticais escuras (o pior falso positivo de CT!)
    n_doors = int(rng.integers(1, 4))
    for _ in range(n_doors):
        dw = int(rng.integers(24, 115))
        dh = int(rng.integers(60, 240))
        dx = int(rng.integers(0, max(1, w - dw)))
        dy = int(rng.integers(0, max(1, h - dh)))
        dark_gain = float(rng.uniform(0.12, 0.42))
        bg[dy:dy + dh, dx:dx + dw] = np.clip(
            bg[dy:dy + dh, dx:dx + dw].astype(np.float32) * dark_gain, 0, 255
        ).astype(np.uint8)

    # Leve filtro bilinear/mipmap estilo OpenGL do Xash3D
    if rng.random() < 0.4:
        bg = cv2.GaussianBlur(bg, (3, 3), float(rng.uniform(0.3, 0.7)))
    return bg


def _paste_bot(bg: np.ndarray, render_item: dict, bx: int, by: int, bw: int, bh: int,
               rng: np.random.Generator, occlude_bottom: float = 0.0) -> tuple[int, int, int, int] | None:
    """Compoe o bot renderizado em `bg` com iluminacao/distancia e oclusao opcional."""
    H, W = bg.shape[:2]
    fg = render_item["bgr"]
    alpha = render_item["alpha"]
    if occlude_bottom > 0.0:
        keep_h = max(8, int(round(fg.shape[0] * (1.0 - occlude_bottom))))
        fg = fg[:keep_h]
        alpha = alpha[:keep_h]
        bh = max(16, int(round(bh * (1.0 - occlude_bottom))))

    fg_r = cv2.resize(fg, (bw, bh), interpolation=cv2.INTER_LINEAR)
    al_r = cv2.resize(alpha, (bw, bh), interpolation=cv2.INTER_LINEAR)
    # Variacao de iluminacao GoldSrc (tuneis escuros a sol aberto)
    fg_r = A._photometric_jitter(fg_r, rng, 0.40, 1.35)
    # Bots distantes sofrem mais filtragem mipmap/blur
    if bh < 65 and rng.random() < 0.7:
        fg_r = cv2.GaussianBlur(fg_r, (3, 3), float(rng.uniform(0.4, 0.9)))

    x0, y0 = max(0, bx), max(0, by)
    x1, y1 = min(W, bx + bw), min(H, by + bh)
    if x1 - x0 < 10 or y1 - y0 < 14:
        return None
    sx0, sy0 = x0 - bx, y0 - by
    al_sub = al_r[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
    if int(np.count_nonzero(al_sub > 100)) < 40:
        return None
    # Calcula bbox justa pelos pixels visiveis da silhueta
    ys, xs = np.where(al_sub > 80)
    gx0, gy0 = x0 + int(xs.min()), y0 + int(ys.min())
    gx1, gy1 = x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1

    a = cv2.GaussianBlur(al_sub.astype(np.float32) * (1.0 / 255.0), (3, 3), 0.5)[..., None]
    patch_fg = fg_r[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32)
    patch_bg = bg[y0:y1, x0:x1].astype(np.float32)
    bg[y0:y1, x0:x1] = np.clip(patch_fg * a + patch_bg * (1.0 - a), 0, 255).astype(np.uint8)
    return (gx0, gy0, gx1, gy1)


GAME_W, GAME_H = 1280, 720
HUD_CUT = 0.89          # yolo_cs.detect() zera tudo abaixo de 89% da altura antes do YOLO


def load_real_frames(dirs: list[str], max_frames: int = 2000) -> list[np.ndarray]:
    """Carrega screenshots reais do Xash3D (SEM bots) usados como fundo/negativos."""
    paths: list[str] = []
    for d in dirs:
        for root, _dirs, files in os.walk(d):
            paths += [os.path.join(root, f) for f in sorted(files)
                      if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    frames = []
    for p in paths[:max_frames]:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        if img.shape[:2] != (GAME_H, GAME_W):
            img = cv2.resize(img, (GAME_W, GAME_H), interpolation=cv2.INTER_AREA)
        frames.append(img)
    return frames


def _letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Mesmo letterbox do ultralytics na inferencia (cinza 114, centralizado)."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = int(round(w * s)), int(round(h * s))
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, s, ox, oy


def _make_real_sample(frame: np.ndarray, bank: list, rng: np.random.Generator,
                      img_size: int, neg_frac: float = 0.30) -> tuple[np.ndarray, list[str]]:
    """Cola sprites 3D dos `.mdl` sobre um screenshot REAL (1280x720) do Xash3D.

    Cobre as lacunas vistas ao vivo: bots muito proximos/cortados pela borda ou
    pela mascara de HUD, iluminacao casada com o local (tuneis escuros) e
    negativos reais (viewmodel da arma, sangue, portas, ceu)."""
    img = frame.copy()
    H, W = img.shape[:2]
    cut = int(H * HUD_CUT)
    boxes: list[tuple[int, int, int, int, int]] = []
    if rng.random() >= neg_frac:
        n_bots = int(rng.choice([1, 1, 1, 2, 2, 3]))
        placed: list[tuple[int, int, int, int]] = []
        for _ in range(n_bots):
            cls_id, is_crouch, sprite = bank[int(rng.integers(0, len(bank)))]
            aspect = float(rng.uniform(0.68, 0.85)) if is_crouch else float(rng.uniform(0.45, 0.56))
            k = 0.70 if is_crouch else 1.0
            if rng.random() < 0.22:
                # Muito perto: maior que a tela, cortado embaixo (HUD) e/ou nas laterais
                bh = int(np.exp(rng.uniform(math.log(340), math.log(900))) * k)
                bw = int(round(bh * aspect))
                bx = int(rng.integers(-bw // 3, max(-bw // 3 + 1, W - 2 * bw // 3)))
                by = int(rng.integers(int(H * 0.02), int(H * 0.42)))
            else:
                bh = int(np.exp(rng.uniform(math.log(36), math.log(440))) * k)
                bw = max(14, int(round(bh * aspect)))
                bx = int(rng.integers(-bw // 4, max(-bw // 4 + 1, W - 3 * bw // 4)))
                feet = int(rng.integers(int(H * 0.38), int(H * 0.97)))
                by = feet - bh
            if any(abs((bx + bw / 2) - (px + pw / 2)) < min(bw, pw) * 0.55 and
                   abs((by + bh / 2) - (py + ph / 2)) < min(bh, ph) * 0.55 for px, py, pw, ph in placed):
                continue
            # Iluminacao casada com o fundo local (o bot no tunel escuro fica escuro)
            rx0, ry0 = max(0, bx), max(0, by)
            rx1, ry1 = min(W, bx + bw), min(cut, by + bh)
            sp = sprite
            if rx1 - rx0 > 4 and ry1 - ry0 > 4:
                lum = float(cv2.cvtColor(img[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY).mean())
                gain = float(np.clip((lum / 118.0) ** 0.75, 0.30, 1.25))
                sp = {"bgr": np.clip(sprite["bgr"].astype(np.float32) * gain, 0, 255).astype(np.uint8),
                      "alpha": sprite["alpha"]}
            if rng.random() < 0.5:
                sp = {"bgr": cv2.flip(sp["bgr"], 1), "alpha": cv2.flip(sp["alpha"], 1)}
            occ = float(rng.uniform(0.22, 0.44)) if (not is_crouch and bh < 300 and rng.random() < 0.2) else 0.0
            box = _paste_bot(img, sp, bx, by, bw, bh, rng, occlude_bottom=occ)
            if box is None:
                continue
            placed.append((bx, by, bw, bh))
            x0, y0, x1, y1 = box
            y1 = min(y1, cut)
            if y1 - y0 >= 20 and x1 - x0 >= 8:
                boxes.append((cls_id, x0, y0, x1, y1))
    img[cut:] = 0
    lb, s, ox, oy = _letterbox(img, img_size)
    labels = []
    for cls_id, x0, y0, x1, y1 in boxes:
        X0, Y0, X1, Y1 = x0 * s + ox, y0 * s + oy, x1 * s + ox, y1 * s + oy
        labels.append(f"{cls_id} {(X0 + X1) / 2 / img_size:.6f} {(Y0 + Y1) / 2 / img_size:.6f} "
                      f"{(X1 - X0) / img_size:.6f} {(Y1 - Y0) / img_size:.6f}")
    return lb, labels


def generate_synthetic_dataset(cstrike_dir: str, out_dir: str,
                               n_train: int = 840, n_val: int = 160,
                               img_size: int = 640, seed: int = 2026,
                               real_frames: list[np.ndarray] | None = None,
                               real_frac: float = 0.6) -> str:
    """Gera dataset YOLO (2 classes: 0=ct, 1=t) a partir dos `.mdl` e `.wad` locais.

    Com `real_frames` (screenshots reais SEM bots), `real_frac` das imagens usam
    esses quadros como fundo (letterbox + mascara de HUD iguais a inferencia)."""
    models, wads = A.discover_assets(cstrike_dir)
    if not models:
        raise FileNotFoundError(f"Nenhum .mdl encontrado em {cstrike_dir}\\models\\player")
    wad_textures = A.load_wad_textures(wads, max_textures=220, seed=seed)

    # Pre-renderiza um banco rico de sprites 3D dos 8 modelos em varias poses e angulos.
    # 300 px de altura (custo igual ao de 120 px) p/ bots de perto nao virarem borrao.
    print(f"[train_yolo_cs] pre-renderizando sprites 3D dos {len(models)} modelos .mdl...")
    stand_poses = (("idle1", 0), ("ref_aim_ak47", 0), ("ref_aim_carbine", 0), ("ref_aim_onehanded", 0))
    crouch_poses = (("crouch_idle", 0), ("crouch_aim_ak47", 0), ("crouch_aim_carbine", 0))
    yaws = tuple(float(a) for a in range(0, 360, 30))  # 12 angulos

    bank: list[tuple[int, bool, dict]] = []  # (cls_id 0=ct/1=t, is_crouch, render)
    for nm, mpath in sorted(models.items()):
        cls_id = 0 if nm in A.CT_MODELS else 1
        mdl = A.StudioMDL(mpath)
        for seq, fr in stand_poses:
            for yaw in yaws:
                bank.append((cls_id, False, mdl.render(seq, fr, yaw, out_h=300, out_w=150, margin=2.0)))
        for seq, fr in crouch_poses:
            for yaw in yaws[::2]:
                bank.append((cls_id, True, mdl.render(seq, fr, yaw, out_h=210, out_w=160, margin=2.0)))

    rng = np.random.default_rng(seed)
    # Separa os quadros reais entre treino e validacao (sem vazamento de fundo)
    real_split: dict[str, list[np.ndarray]] = {"train": [], "val": []}
    if real_frames:
        order = rng.permutation(len(real_frames))
        n_val_frames = max(1, int(round(len(real_frames) * 0.15)))
        real_split["val"] = [real_frames[i] for i in order[:n_val_frames]]
        real_split["train"] = [real_frames[i] for i in order[n_val_frames:]]
    for split, count in (("train", n_train), ("val", n_val)):
        img_dir = os.path.join(out_dir, "images", split)
        lbl_dir = os.path.join(out_dir, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        for idx in range(count):
            pool = real_split[split]
            if pool and rng.random() < real_frac:
                frame = pool[int(rng.integers(0, len(pool)))]
                bg, labels = _make_real_sample(frame, bank, rng, img_size)
                cv2.imwrite(os.path.join(img_dir, f"{idx:05d}.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
                with open(os.path.join(lbl_dir, f"{idx:05d}.txt"), "w") as f:
                    f.write("\n".join(labels))
                continue
            bg = _make_rich_cs_background(wad_textures, img_size, img_size, rng)
            labels = []
            # 28% cenas totalmente vazias (hard negatives de portas/caixas/paredes/sombras)
            if rng.random() >= 0.28:
                n_bots = int(rng.choice([1, 1, 2, 2, 3, 4]))
                placed = []
                for _ in range(n_bots):
                    cls_id, is_crouch, sprite = bank[int(rng.integers(0, len(bank)))]
                    # Escalas de longe (32px) ate bem perto (250px)
                    if is_crouch:
                        bh = int(np.exp(rng.uniform(math.log(28), math.log(175))))
                        bw = max(18, int(round(bh * float(rng.uniform(0.68, 0.85)))))
                    else:
                        bh = int(np.exp(rng.uniform(math.log(34), math.log(255))))
                        bw = max(14, int(round(bh * float(rng.uniform(0.45, 0.56)))))
                    bx = int(rng.integers(8, max(9, img_size - bw - 8)))
                    by = int(rng.integers(16, max(17, img_size - bh - 16)))
                    # Evita sobreposicao excessiva entre bots
                    if any(abs(bx - px) < min(bw, pw) * 0.55 and abs(by - py) < min(bh, ph) * 0.55
                           for px, py, pw, ph in placed):
                        continue
                    # 25% de chance de oclusao parcial inferior (bot atras de caixa/muro)
                    occ = float(rng.uniform(0.22, 0.44)) if (not is_crouch and rng.random() < 0.25) else 0.0
                    # Espelhamento horizontal aleatorio
                    sp = sprite
                    if rng.random() < 0.5:
                        sp = {"bgr": cv2.flip(sprite["bgr"], 1), "alpha": cv2.flip(sprite["alpha"], 1)}
                    box = _paste_bot(bg, sp, bx, by, bw, bh, rng, occlude_bottom=occ)
                    if box is not None:
                        x0, y0, x1, y1 = box
                        xc = (x0 + x1) * 0.5 / img_size
                        yc = (y0 + y1) * 0.5 / img_size
                        wn = (x1 - x0) / img_size
                        hn = (y1 - y0) / img_size
                        labels.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
                        placed.append((bx, by, bw, bh))

            cv2.imwrite(os.path.join(img_dir, f"{idx:05d}.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(lbl_dir, f"{idx:05d}.txt"), "w") as f:
                f.write("\n".join(labels))

    yaml_path = os.path.join(out_dir, "cs16.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {out_dir.replace(os.sep, '/')}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("names:\n  0: ct\n  1: t\n")
    return yaml_path


def train_cs16_yolo(cstrike_dir: str = "", out_weights: str = "",
                    base_model: str = "yolo11s.pt",
                    n_train: int = 840, n_val: int = 160,
                    epochs: int = 20, batch: int = 32, imgsz: int = 640,
                    freeze: int = 10, real_bg: list[str] | None = None,
                    real_frac: float = 0.6, keep_dataset: str = "") -> str:
    """Gera o dataset local a partir dos `.mdl`/`.wad` (+ screenshots reais sem bots,
    se `real_bg`) e faz fine-tuning em GPU."""
    import torch
    from ultralytics import YOLO

    cdir = A.find_cstrike_dir(cstrike_dir)
    if cdir is None:
        raise RuntimeError("Pasta cstrike com models/player/*.mdl nao encontrada.")
    if not out_weights:
        out_weights = default_cs16_weights_path()
    os.makedirs(os.path.dirname(os.path.abspath(out_weights)), exist_ok=True)

    # Reaproveita o peso base se ja estiver no cache
    cache_dir = os.path.dirname(os.path.abspath(out_weights))
    base_path = os.path.join(cache_dir, base_model) if not os.path.isabs(base_model) else base_model

    t0 = time.perf_counter()
    real_frames = load_real_frames(real_bg) if real_bg else None
    if real_bg:
        print(f"[train_yolo_cs] {len(real_frames or [])} screenshots reais (sem bots) como fundo, "
              f"real_frac={real_frac:.2f}")
    tmp_dir = keep_dataset or tempfile.mkdtemp(prefix="cs16_yolo_ds_")
    try:
        yaml_path = generate_synthetic_dataset(cdir, tmp_dir, n_train=n_train, n_val=n_val, img_size=imgsz,
                                               real_frames=real_frames, real_frac=real_frac)
        print(f"[train_yolo_cs] dataset pronto em {time.perf_counter()-t0:.1f}s ({n_train} treino, {n_val} val). "
              f"Iniciando fine-tuning (freeze={freeze}, epochs={epochs})...")
        device = 0 if torch.cuda.is_available() else "cpu"
        model = YOLO(base_path)
        run_dir = os.path.join(tmp_dir, "runs")
        results = model.train(
            data=yaml_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            freeze=freeze,
            workers=0,          # evita overhead de spawn no Windows
            project=run_dir,
            name="cs16",
            exist_ok=True,
            pretrained=True,
            patience=8,
            mosaic=0.7,
            mixup=0.0,
            hsv_h=0.015,        # leve jitter de matiz p/ nao confundir CT azul com T verde!
            hsv_s=0.35,
            hsv_v=0.45,
            degrees=4.0,
            scale=0.45,
            fliplr=0.5,
            verbose=False,
        )
        best_pt = os.path.join(str(results.save_dir), "weights", "best.pt")
        if not os.path.isfile(best_pt):
            best_pt = os.path.join(str(results.save_dir), "weights", "last.pt")
        shutil.copy2(best_pt, out_weights)
        print(f"[train_yolo_cs] modelo salvo em {out_weights} (total {time.perf_counter()-t0:.1f}s)")
        return out_weights
    finally:
        if not keep_dataset:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--base", default="yolo11s.pt")
    ap.add_argument("--train-images", type=int, default=840)
    ap.add_argument("--val-images", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--freeze", type=int, default=10)
    ap.add_argument("--real-bg", nargs="*", default=[],
                    help="pastas com screenshots REAIS do Xash3D SEM bots (fundos/negativos)")
    ap.add_argument("--real-frac", type=float, default=0.6, help="fracao das imagens com fundo real")
    ap.add_argument("--keep-dataset", default="", help="gera o dataset nesta pasta e nao apaga")
    a = ap.parse_args()
    train_cs16_yolo(a.assets, a.out, a.base, a.train_images, a.val_images,
                    a.epochs, a.batch, a.imgsz, a.freeze, a.real_bg, a.real_frac, a.keep_dataset)


if __name__ == "__main__":
    main()
