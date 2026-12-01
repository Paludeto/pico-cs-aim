# pico-cs-aim

**Controle em malha fechada (PID 1 kHz em RP2040 via USB HID) aplicado ao Counter-Strike 1.6 offline (Xash3D FWGS + YaPB)**

Derivado do projeto acadêmico [`pico-aim`](https://github.com/Paludeto/pico-aim) (Sistemas Microcontrolados — UTFPR Apucarana), este repositório isola e documenta de ponta a ponta a aplicação do controlador PID de ponto fixo (`Q16.16 @ 1 kHz`) no CS 1.6 compilado localmente do código-fonte.

> **Escopo:** projetado exclusivamente para a instalação **offline, LAN, contra bots (YaPB)**, com bloqueio de rede no Firewall do Windows ativo. Não utilize em servidores online.

---

## Arquitetura

```mermaid
flowchart LR
    subgraph PC ["Host PC (Python · 60 Hz)"]
        direction TB
        CS["CS 1.6 offline (Xash3D FWGS + YaPB)"] -->|Captura tela| VIS["--source vision\nYOLO11 GPU + assets .mdl/.wad"]
        CS -->|UDP 127.0.0.1:27099\ncl_aimexport 1| ENG["--source engine\nProjeção 3D exata + ident_engine"]
    end

    subgraph PICO ["Raspberry Pi Pico (RP2040 · C11)"]
        direction TB
        C0["Core 0: TinyUSB (CDC + HID) · BOOTSEL · LED"]
        C1["Core 1: Alarme 1 kHz · Estimador + PID Q16.16"]
        C0 --> C1
        C1 --> C0
    end

    VIS -->|"USB CDC (ex, ey + CRC-8)"| C0
    ENG -->|"USB CDC (ex, ey + CRC-8)"| C0
    C0 -->|"USB HID (mouse relativo dx, dy @ 1 kHz)"| CS
```

Duas fontes de medição estão disponíveis usando exatamente o mesmo firmware e protocolo CDC:
- **`--source vision`:** captura de tela (`dxcam`/`mss`) + detector **YOLO11 em GPU** treinado automaticamente a partir dos modelos 3D `.mdl` e texturas `.wad` locais (com fallback CPU HOG+MLP via `--detector hog`).
- **`--source engine`:** patch opcional no motor open-source Xash3D FWGS (`patches/xash3d_aimexport.patch`) que envia câmera e entidades via UDP loopback (`cl_aimexport 1`) para calibração exata da planta (`ident_engine`) e testes determinísticos de controle.

---

## Estrutura do Repositório

```text
pico-cs-aim/
├── firmware/                     # Firmware RP2040 (C11, Pico SDK 2.x) + binário prebuilt/cursor_tracker.uf2
├── patches/
│   └── xash3d_aimexport.patch    # Patch opcional para Xash3D FWGS (commit c33bd133) -> cvar cl_aimexport
├── host/
│   ├── common/protocol.py        # Framing binário USB CDC + CRC-8 + conversão Q16.16
│   ├── csaim/                    # Visão (YOLO/HOG), assets .mdl/.wad, fonte engine e ident_engine
│   ├── tests/test_csaim.py       # Testes automatizados (sem precisar de hardware)
│   ├── requirements.txt          # Dependências base (CPU + engine)
│   └── requirements-gpu.txt      # Dependências opcionais (PyTorch CUDA + Ultralytics YOLO11)
└── docs/
    ├── cs16_offline_windows11.md # Instalação completa do CS 1.6 offline compilado do código-fonte
    └── calibracao_e_uso.md       # Identificação de ganho/latência, sintonia PID e solução de problemas
```

---

## Reprodução do Zero em Outra Máquina (Windows 11 x64)

### 1. Instalar o CS 1.6 offline (Xash3D FWGS + YaPB)

Siga o passo a passo completo em [`docs/cs16_offline_windows11.md`](docs/cs16_offline_windows11.md).
- Se for usar **`--source engine`** e a identificação automática de ganho (`ident_engine`), aplique também a **Etapa 5b** (`git apply patches/xash3d_aimexport.patch`) antes de compilar o Xash3D.
- Aplique a **Etapa 8** (regras de firewall bloqueando `xash3d.exe` na rede).

### 2. Gravar o firmware na Raspberry Pi Pico

1. Segure o botão **BOOTSEL** da Pico ao conectar o cabo micro-USB.
2. Copie [`firmware/prebuilt/cursor_tracker.uf2`](firmware/prebuilt/cursor_tracker.uf2) para a unidade `RPI-RP2`.
3. A placa reinicia como porta serial (`COMx`, ex.: `COM5`) + mouse HID. O LED (`GP25`) pisca 1×/s em `OFF`.

*(Para compilar o firmware do zero com Pico SDK 2.x, consulte `firmware/CMakeLists.txt`.)*

### 3. Configurar mouse no Windows e no CS 1.6

- **Windows:** *Configurações → Bluetooth e dispositivos → Mouse → Configurações adicionais → Opções do ponteiro*: desmarque **"Aprimorar precisão do ponteiro"** e deixe a velocidade em **6/11**.
- **CS 1.6:** deixe o vídeo em **modo janela** (`1280×720` OpenGL) e, no console (`~`), rode:
  ```text
  m_rawinput 1
  m_filter 0
  m_customaccel 0
  sensitivity 3.0
  yb_join_after_player 0
  yb_quota 8
  ```

### 4. Instalar o ambiente Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r host\requirements.txt
```

**Opcional — GPU NVIDIA para detecção por visão em 60+ FPS (YOLO11):**
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r host\requirements-gpu.txt

# Treina cs16_yolo11s.pt localmente a partir dos .mdl e .wad em %USERPROFILE%\cs16\cstrike
cd host
..\.venv\Scripts\python.exe -m csaim.train_yolo_cs
```

### 5. Calibrar ganho da planta (`g`) e latência (`L`)

Com o jogo aberto, vivo, em foco, `cl_aimexport 1` no console e `BOOTSEL` habilitado na Pico (não mexa no mouse):

```powershell
cd host
..\.venv\Scripts\python.exe -m csaim.ident_engine --port COM5 --amps 4,8 --out ident.json
```

Valores de referência medidos em `1280×720` (`fov_x = 106,26°`, `sensitivity 3.0`, `m_rawinput 1`):
- **Ganho da planta:** `g = 0.551 px/count` (`k = 0.0658°/count`, `R² = 0.99996`, linearidade perfeita)
- **Latência:** `L = 1 ms` (`--source engine`) ou `L ≈ 15–25 ms` (`--source vision`)

Veja todos os detalhes de calibração, fórmula analítica para qualquer `sensitivity`/resolução e sintonia do PID em [`docs/calibracao_e_uso.md`](docs/calibracao_e_uso.md).

### 6. Rodar

A partir de `host/`:

```powershell
# Testar apenas a detecção por visão (sem conectar a Pico)
..\.venv\Scripts\python.exe -m csaim --dry-run --team ct --show

# Malha fechada por visão (YOLO GPU + Pico em COM5)
..\.venv\Scripts\python.exe -m csaim --port COM5 --team ct --aim chest --plant-gain 0.551 --latency 18 --kp 0.05 --deadband 4 --max-dist 340 --show

# Malha fechada pela fonte engine (requer cl_aimexport 1 no console do CS)
..\.venv\Scripts\python.exe -m csaim --port COM5 --source engine --team ct --aim chest --plant-gain 0.551 --latency 2 --kp 0.06 --deadband 3
```

Por padrão, o `csaim` prioriza **alvos mais próximos do jogador** (`--priority nearest` — distância 3D real no modo `engine` e altura aparente da caixa no modo `vision`). Para priorizar o alvo mais próximo do centro da mira, passe `--priority crosshair`.

---

## Controles Rápidos

**Hotkeys globais (funcionam com o CS 1.6 em foco):**

| Tecla | Ação |
|---|---|
| `F9` | Arma / desarma modo `AUTO` na Pico |
| `F8` | Alterna time alvo (`ALL` → `CT` → `T`) |
| `F7` | Alterna mira (`chest` ↔ `head`) |
| `F10` / `F11` | Inverte sinal Y / X |
| `F6` | Reseta o lock atual |

**Terminal ou janela `--show`:**
`0/1/2` modo (`OFF`/`AUTO`/`IDENT`), `k i d l z g f` selecionam parâmetro do controlador, `+`/`-` ajustam, `e` estimador, `s`/`o` salvam/carregam na flash da Pico (somente em `OFF`), `[`/`]` ajustam limiar de confiança, `v` alterna `--show`, `q` sai.

---

## Testes Automatizados

```powershell
.\.venv\Scripts\python.exe host\tests\test_csaim.py
```
