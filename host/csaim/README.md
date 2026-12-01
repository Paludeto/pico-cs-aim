# csaim — assistente de mira para CS 1.6 offline (Xash3D FWGS)

Porte do controlador deste projeto para a instalação local de Counter-Strike 1.6
(a de [`docs/cs16_offline_windows11.md`](../../docs/cs16_offline_windows11.md)),
**sem tocar no firmware nem no motor do jogo**. A visão computacional roda no PC
e acha o bot usando os **assets locais** (`models/player/*.mdl` e `*.wad`); a
Pico continua sendo o atuador, com o mesmo PID de 1 kHz e o mesmo protocolo CDC
usados pelo `tracker`.

```text
janela do CS (pixels)                              Pico (COM5)              Windows
   captura 60 Hz                                   PID 1 kHz (igual)        mouse capturado
        │ detector multi-escala (.mdl + .wad)           ▲                      ▲
        ▼ erro = alvo − CENTRO da tela                  │ HID mouse relativo   │
   MEAS (ex,ey) ───────────── USB CDC ─────────────►  gira a visão até o alvo no centro
```

> **Escopo:** feito para a instalação **offline, LAN, contra bots**, com o
> firewall da Etapa 8 do guia ativo. Não use em servidores online.

## Como funciona a detecção (sem calibração manual)

O `csaim` usa automaticamente **YOLO11 em GPU (CUDA)** quando `torch` + `ultralytics` estão instalados (ou cai para o detector CPU-only em 2 estágios HOG+MLP com `--detector hog`), sempre treinado/combinado aos seus **assets locais** em `%USERPROFILE%\cs16\cstrike`:

1. **Modelo nativo CS 1.6 (`cs16_yolo11s.pt`, padrão):** fine-tuning de `yolo11s.pt` com backbone COCO congelado (`freeze=10`) sobre os 8 modelos 3D `.mdl` (`0: ct`, `1: t`) e as texturas `.wad` locais (incluindo portas escuras, pilares, caixas e sombras como negativos). Roda em **~6–10 ms/quadro na RTX 4070 Ti SUPER** (>100 Hz) e usa as **hitboxes reais** (`mstudiobbox_t`) de cabeça e peito dos `.mdl`. Para retreinar: `python -m csaim.train_yolo_cs`.
2. **Modo COCO Pose (`--model yolo11s-pose.pt`):** alternativa sem fine-tuning que usa keypoints reais de cabeça/ombros + classificador CT vs T de 3 zonas anatômicas treinado nos `.mdl` locais (`assets_cs.py`).
3. **Máscara de HUD/viewmodel e lock compensado por câmera:** descarta a arma/mãos em primeira pessoa, radar e barra inferior de HUD, e usa `cv2.phaseCorrelate` apenas para prever a posição do alvo travado durante giros de câmera do PID.

## Rodar

A partir de `host/`:

```powershell
# Testar apenas a visão (sem conectar a Pico)
python -m csaim --dry-run --show

# Rodar com a Pico mirando apenas em CTs ou Ts
python -m csaim --port COM5 --team ct --show
python -m csaim --port COM5 --team t --aim head --mode auto --kp 0.04 --deadband 4
```

- `--team all|ct|t` escolhe o time alvo (alternável em jogo com `F8` ou `t`).
- `--aim chest|head` escolhe a hitbox/keypoint alvo (alternável com `F7` ou `h`).
- `--conf 0.42` ajusta a confiança mínima do YOLO (em tempo real com `[` e `]`).
- `--model auto|cs16_yolo11s.pt|yolo11s-pose.pt` seleciona o modelo YOLO (`--detector hog` força o modo CPU).
- `--max-dist 320` restringe a busca a um raio ao redor da mira (FOV).
- `--assets CAMINHO\cstrike` informa uma pasta diferente de `%USERPROFILE%\cs16\cstrike`.
- `python -m csaim.train_yolo_cs` retreina `cs16_yolo11s.pt` a partir dos `.mdl` e `.wad` locais.

## Preparar o jogo

1. Rode o CS **em janela ou borderless** (não fullscreen exclusivo), senão a
   captura de tela pode sair preta.
2. No console (`~`), **desligue a aceleração/suavização do mouse** para a planta
   ficar linear: `m_filter 0`, `m_customaccel 0`, e deixe `sensitivity` fixo.
3. Suba uma partida com bots (`Create Server` + `yb_quota`).

## Acertar o sinal (se a mira FUGIR do alvo)

Se ao armar (`F9` / tecla `1`) a mira disparar para longe do alvo em vez de ir
até ele, inverta o eixo correspondente:

- em tempo real (com o jogo em foco): `F11` inverte X, `F10` inverte Y;
- no terminal/`--show`: `u` inverte X, `y` inverte Y;
- na linha de comando: `--invert-x`, `--invert-y`.

## Teclas (resumo)

**Globais (funcionam com o jogo em foco):**

| Tecla | Ação |
|---|---|
| `F8` | Alterna time alvo (`ALL` → `CT` → `T`) |
| `F7` | Alterna hitbox de mira (`chest` ↔ `head`) |
| `F9` | Arma / desarma o modo `AUTO` na Pico |
| `F10` / `F11` | Inverte sinal Y / X |
| `F6` | Reseta o lock atual |

**Terminal ou janela `--show`:**

```text
0/1/2  modo        k i d l z g f  seleciona   + / -  ajusta   e estimador   s/o flash
t      time (ALL/CT/T)      h  mira (chest/head)      [ / ]  limiar -/+
m      movimento compensado on/off    n  mascara HUD/arma on/off
u / y  inverte X / Y        w  salva config (--calib)    v  depuracao    q  sai
```
