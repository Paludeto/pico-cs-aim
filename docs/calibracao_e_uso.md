# Calibração do Microcontrolador e Guia de Uso (`pico-cs-aim`)

Este documento cobre a modelagem da planta no CS 1.6, a calibração de ganho (`g`) e latência (`L`), a sintonia do controlador PID na Raspberry Pi Pico e o uso das duas fontes de detecção (`vision` e `engine`).

---

## 1. Modelo Físico da Planta no CS 1.6 (GoldSrc)

No CS 1.6 com mouse capturado e `m_rawinput 1`, cada contagem relativa enviada pela Pico via USB HID gira o ângulo de visão linearmente:

$$\Delta\theta = \text{sensitivity} \times m_{\text{yaw}} \times \Delta c$$

Com o padrão do CS 1.6 ($m_{\text{yaw}} = m_{\text{pitch}} = 0{,}022^\circ/\text{count}$) e `sensitivity 3.0`:

$$k = 3{,}0 \times 0{,}022 = 0{,}0660^\circ/\text{count}$$

Convertendo graus para pixels no centro da tela em resolução $W \times H$ com campo de visão horizontal $\text{FOV}_x$:

$$\text{px/deg} = \frac{W / 2}{\tan(\text{FOV}_x / 2)} \cdot \frac{\pi}{180}$$

Para **`1280×720`** ($\text{FOV}_x = 106{,}26^\circ$, $\text{FOV}_y = 73{,}74^\circ$):
- $\text{px/deg} = 8{,}378\ \text{px/}^\circ$
- **Ganho teórico no centro da tela:** $g = 0{,}0660 \times 8{,}378 = \mathbf{0{,}553\ \text{px/count}}$

### Medição real obtida em bancada (`ident_engine`, 01/12/2026)

Na máquina de referência (`1280×720`, `m_rawinput 1`, `sensitivity 3.0`, amplitude `A = 8 counts/ms`):

| Eixo | $k$ medido (°/count) | Latência $L$ | $R^2$ | RMS | Ganho $g$ (px/count) |
|---|---|---|---|---|---|
| **Yaw (X)** | `-0.06581` | **1 ms** | `0.99996` | `0.49°` | **0.551** |
| **Pitch (Y)** | `+0.06587` | **1 ms** | `0.99994` | `0.12°` | **0.552** |

O erro em relação ao valor teórico (`0.553 px/count`) é de **0,3%**, confirmando planta puramente integradora e linear.

> **Importante:** se você mudar `sensitivity`, `m_yaw` ou a resolução do jogo, o ganho `g` muda proporcionalmente. Você pode recalcular pela fórmula acima ou re-executar o `ident_engine`.

---

## 2. Como Rodar a Identificação Automática (`ident_engine`)

### Pré-requisitos
1. Xash3D compilado com [`patches/xash3d_aimexport.patch`](../patches/xash3d_aimexport.patch) (Etapa 5b de [`cs16_offline_windows11.md`](cs16_offline_windows11.md)).
2. No console do CS (`~`), dentro de uma partida (vivo, olhando para o horizonte — não para o chão/teto):
   ```text
   cl_aimexport 1
   m_rawinput 1
   m_filter 0
   m_customaccel 0
   ```
3. Na Raspberry Pi Pico: dê um **toque curto no botão BOOTSEL** para habilitar a saída HID (`enabled=1`).

### Execução

A partir de `host/`:
```powershell
..\.venv\Scripts\python.exe -m csaim.ident_engine --port COM5 --amps 4,8 --out ident.json
```

Assim que o contador regressivo (`3, 2, 1`) começar, **clique na janela do CS 1.6 para deixá-la em foco** e **não mexa no mouse** durante os ~4 s de cada amplitude.
- O script injeta degraus `+A`, `-A` e sequência PRBS7 via `MODE_IDENT` da Pico e ajusta `angulo(t) = a + k * contagens(t - L)`.
- Rodadas em que a janela ficou sem foco (`R² < 0.90` ou `|k| < 1e-4`) são automaticamente descartadas com aviso.
- Se `gain_spread > 15%` entre amplitudes diferentes, há aceleração de ponteiro ativa — confira `m_rawinput 1`, `m_customaccel 0` e a opção *"Aprimorar precisão do ponteiro"* no Windows.

---

## 3. Sintonia do Controlador PID na Pico

Os parâmetros ficam na RAM da Pico e podem ser salvos na flash (pressionando `s` no terminal do `csaim` com o modo em `OFF`):

| Parâmetro | Flag CLI | Tecla | Ponto de partida (`engine`) | Ponto de partida (`vision`) | Efeito |
|---|---|---|---|---|---|
| Ganho da planta `g` | `--plant-gain` | `g` | `0.551` *(medido)* | `0.551` *(medido)* | Escala o estimador de latência (Smith predictor) |
| Latência `L` (ms) | `--latency` | `l` | `1`–`3` | `15`–`25` | Compensa atraso captura + inferência + USB |
| Proporcional `Kp` | `--kp` | `k` | `0.06`–`0.10` | `0.04`–`0.07` | Velocidade de aproximação (suba até oscilar e recue ~25%) |
| Integral `Ki` | `--ki` | `i` | `0.0` | `0.0` | Normalmente `0` (a planta já é um integrador) |
| Derivativo `Kd` | `--kd` | `d` | `0.0` | `0.0` | Amortecimento extra se houver overshoot |
| Zona morta (px) | `--deadband` | `z` | `2`–`3` | `4`–`6` | Zera micro-oscilações ao redor do alvo |
| Estimador | `--no-estimator` | `e` | ligado (`1`) | ligado (`1`) | Elimina overshoot por atraso entre 60 Hz e 1 kHz |

### Verificar sinais dos eixos
Se, ao armar (`F9` / tecla `1`), a mira **fugir** do alvo em vez de convergir:
1. Solte o `BOOTSEL` ou desarme com `F9` (o failsafe de 100 ms já zera a saída ao perder o alvo).
2. Inverta o eixo divergente (`F11` / `--invert-x` para X, `F10` / `--invert-y` para Y) e rearme.

---

## 4. Uso no Dia a Dia

### Modo 1 — Visão Computacional (`--source vision`, padrão)
Não requer o patch no motor do jogo; usa captura de tela + **YOLO11 em GPU** (ou fallback CPU `--detector hog`):

```powershell
cd host
# 1. Testar detecção visual sem mover a mira
..\.venv\Scripts\python.exe -m csaim --dry-run --team ct --show

# 2. Rodar com a Pico em COM5
..\.venv\Scripts\python.exe -m csaim --port COM5 --team ct --aim chest --plant-gain 0.551 --latency 18 --kp 0.05 --deadband 4 --max-dist 340 --show
```

**Treinar ou retreinar o modelo YOLO11 localmente (`cs16_yolo11s.pt`):**
```powershell
cd host
# Apenas assets .mdl e .wad locais (~4-5 min na RTX 4070 Ti SUPER)
..\.venv\Scripts\python.exe -m csaim.train_yolo_cs

# Com pasta de screenshots reais do mapa vazio (reduz ainda mais falsos positivos em mapas reais)
..\.venv\Scripts\python.exe -m csaim.train_yolo_cs --real-bg C:\caminho\screenshots_mapa
```

Alternativa sem fine-tuning (COCO Pose + classificador CT/T dos `.mdl`):
```powershell
..\.venv\Scripts\python.exe -m csaim --port COM5 --team ct --model yolo11s-pose.pt --conf 0.30 --show
```

### Modo 2 — Dados do Motor (`--source engine`)
Requer Xash3D compilado com `patches/xash3d_aimexport.patch` e `cl_aimexport 1` no console do CS:

```powershell
cd host
..\.venv\Scripts\python.exe -m csaim --port COM5 --source engine --team ct --aim chest --plant-gain 0.551 --latency 2 --kp 0.06 --deadband 3
```

---

## 5. Solução de Problemas

| Sintoma | Causa e solução |
|---|---|
| `janela do jogo nao encontrada` | Deixe o CS em modo janela (`fullscreen "0"` no `video.cfg`) ou passe `--window Counter-Strike` / `--roi left,top,w,h`. |
| `sem pacotes do motor` (`--source engine` / `ident_engine`) | Confirme se `xash.dll` foi compilado com `patches/xash3d_aimexport.patch` e digite `cl_aimexport 1` no console do CS. |
| `a Pico nao entrou em IDENTIFICACAO` | Dê um toque curto no botão físico **BOOTSEL** da Pico (`enabled` precisa ir para `1`). |
| `ident_engine` descarta rodadas (`k=0`) | A janela do CS não estava em foco durante a contagem regressiva. Clique dentro do jogo logo ao iniciar o script. |
| Sem bots no mapa | Entre em um time e rode `yb_quota 8` no console (`~`), ou rode `yb_join_after_player 0` antes de `yb_quota 8`. |
| Mira oscila ao redor do alvo | Suba `--deadband` (ex.: `4` → `6`), reduza `--kp` ou confira se `--plant-gain` e `--latency` batem com sua `sensitivity`. |
| Tela preta no `--show` | O CS está em fullscreen exclusivo; mude para janela (`Windowed`) ou teste `--backend mss`. |
