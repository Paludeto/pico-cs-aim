# Counter-Strike 1.6 offline com bots, compilado do código-fonte (Windows 11 x64)

Guia para montar, em qualquer PC com Windows 11, uma instalação de CS 1.6 que roda offline, com bots, e que pode ser auditada:

- **Engine e jogo compilados localmente** a partir do código-fonte: Xash3D FWGS, cs16-client, ReGameDLL_CS, mainui_cpp e YaPB.
- **Da Valve vêm apenas assets estáticos** (mapas, modelos, sons, texturas), baixados de forma anônima pelo SteamCMD.
- **Nenhum executável de terceiros** vai para a pasta do jogo. A única exceção é a `SDL2.dll` oficial do projeto SDL.

A primeira seção registra o que foi feito na máquina de referência. A segunda é o passo a passo para repetir em outro computador.

---

## 1. Registro da instalação de referência (30/11/2026)

| Item | Valor |
|---|---|
| SO | Windows 11 Pro 10.0.26300, x64 |
| Compilador | Visual Studio 2022 Build Tools (MSVC x64, Windows SDK 10.0.26100) |
| CMake | 4.4.4 (winget `Kitware.CMake`) |
| Python | 3.13 (usado pelo `waf` do Xash3D) |
| Git | 2.46 |
| SDL2 | 2.32.10 (`SDL2-devel-2.32.10-VC.zip`, release oficial do libsdl-org/SDL) |
| xash3d-fwgs | commit `c33bd133e3f643eaa71e7786a55e85d8ea474ffb` |
| cs16-client | commit `4120cba6ca205bed0e0b5e02a9ed51e08d73b080` |
| ReGameDLL_CS | 5.30.0.884-dev (submódulo do cs16-client) |
| YaPB | 4.8.1432 (submódulo do cs16-client) |

### O que foi feito, em ordem

1. Instalação, via `winget`, do CMake e do VS 2022 Build Tools (workload VCTools, sem os componentes recomendados, para economizar disco).
2. Download do SteamCMD pelo zip oficial da Valve, extraído em `cs16_work\deps\steamcmd`.
3. Download do pacote de desenvolvimento do SDL2 (VC) pelo GitHub oficial, extraído em `cs16_work\deps\SDL2`.
4. `git clone --recursive` dos dois repositórios.
5. Download dos assets do servidor dedicado (app 90, mod `cstrike`) com `+login anonymous`. A 1ª execução só atualizou o próprio SteamCMD (código de saída 7); a 2ª baixou os arquivos.
6. Cópia de `valve\` e `cstrike\` para `%USERPROFILE%\cs16` e remoção de **16 binários da Valve** (`client.dll`, `mp.dll`, `hl.dll`, `director.dll` e as versões `.so`/`.dylib`). O `delta.lst` foi mantido. Resultado: 740 MB.
7. Build do Xash3D FWGS com `waf` (x64, MSVC). Foram 600 alvos compilados em cerca de 30 s.
8. Build do cs16-client com CMake (`Visual Studio 17 2022`, `-A x64`, `-DENABLE_YY_THUNKS=OFF`).
9. Alteração em `cstrike\liblist.gam`: `gamedll "dlls\mp.dll"` virou `gamedll "dlls\yapb.dll"`. O original foi salvo em `liblist.gam.orig`.
10. Criação do `run_offline.bat`.
11. Teste com servidor dedicado: YaPB e ReGameDLL carregaram, o `de_dust2` subiu e 4 bots conectaram.

### Binários finais em `%USERPROFILE%\cs16`

| Arquivo | Origem |
|---|---|
| `xash3d.exe`, `xash.dll`, `ref_gl.dll`, `filesystem_stdio.dll`, `menu.dll` | build local do xash3d-fwgs |
| `cstrike\cl_dlls\client_amd64.dll`, `cstrike\cl_dlls\menu_amd64.dll` | build local do cs16-client |
| `cstrike\dlls\mp_amd64.dll` (ReGameDLL), `cstrike\dlls\yapb_amd64.dll` | build local do cs16-client |
| `SDL2.dll` | release oficial do SDL 2.32.10 |

### Diferenças em relação ao runbook original

| Ponto | O que foi feito | Por quê |
|---|---|---|
| `liblist.gam` | `gamedll` passou a apontar para `dlls\yapb.dll` | O YaPB funciona como camada em cima do ReGameDLL: ele carrega primeiro e depois abre o `mp_amd64.dll`. Sem essa troca o jogo roda, mas sem bots. |
| YY-Thunks | Desligado com `-DENABLE_YY_THUNKS=OFF` | É um `.obj` pré-compilado de terceiros (só usado em builds 32-bit para compatibilidade com XP). Ficou fora pela regra de "zero binários de terceiros". |
| Arquivos `.graph` do YaPB | Baixados automaticamente pelo CMake (`scripts/yapb_graph_dl.py`) e empacotados em `cstrike\extras.pk3` | São dados de navegação dos bots, não executáveis. Sem eles os bots precisam gerar a navegação sozinhos. |
| Gerador do CMake | `-G "Visual Studio 17 2022" -A x64` | O README do cs16-client usa `-A Win32`, mas a engine é 64-bit e as duas partes precisam ter a mesma arquitetura. |
| SteamCMD | Zip oficial da Valve, fora da pasta do jogo | O SteamCMD se atualiza sozinho e cria `.exe`/`.dll` próprios, mas eles ficam em `cs16_work\deps\steamcmd`, nunca em `cs16\`. |
| Firewall | Não aplicado | Exige PowerShell como Administrador (veja a Etapa 8). |

---

## 2. Guia de instalação em outro PC (Windows 11 x64)

### Requisitos

- Windows 11 x64, conta com permissão para aceitar UAC (pedidos de permissão de administrador).
- **Cerca de 10–15 GB livres** durante a instalação:

  | Item | Espaço |
  |---|---|
  | VS Build Tools | 4–8 GB |
  | Assets brutos | ~0,9 GB |
  | Cópia final do jogo | ~0,75 GB |
  | Código-fonte | 0,5–1 GB |
  | Pastas de build | 1–2 GB |

  Depois da limpeza (Etapa 9), dá pra recuperar 2–3 GB.
- Internet só durante a instalação. O jogo em si roda offline.

> Todos os comandos abaixo são para **PowerShell**, executados na mesma janela do começo ao fim, porque as variáveis da Etapa 0 se perdem ao fechar a janela.

### Etapa 0 — Variáveis e pastas

```powershell
$env:CS16_WORK = "$env:USERPROFILE\cs16_work"
$env:CS16_RAW  = "$env:CS16_WORK\raw_assets"
$env:CS16_SRC  = "$env:CS16_WORK\src"
$env:CS16_DEPS = "$env:CS16_WORK\deps"
$env:CS16_DIR  = "$env:USERPROFILE\cs16"
New-Item -ItemType Directory -Force -Path $env:CS16_RAW, $env:CS16_SRC, $env:CS16_DEPS, $env:CS16_DIR | Out-Null
```

### Etapa 1 — Ferramentas

```powershell
winget install --id Git.Git -e
winget install --id Python.Python.3.13 -e
winget install --id Kitware.CMake -e
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--quiet --wait --norestart --nocache --add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.Tools.x86.x64 --add Microsoft.VisualStudio.Component.Windows11SDK.22621"
```

- O Build Tools baixa vários GB e pede UAC. Os instaladores MSI rodam **um de cada vez**, então o CMake pode ficar parado em "Iniciando a instalação" até o Visual Studio terminar.
- **Feche e reabra o PowerShell** depois de instalar, para o `PATH` ser atualizado. Em seguida, repita a Etapa 0.

Para conferir:

```powershell
git --version; python --version; cmake --version
Test-Path "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"   # deve ser True
```

### Etapa 2 — SteamCMD e SDL2 (fontes oficiais)

```powershell
$ProgressPreference = 'SilentlyContinue'

# SteamCMD (zip oficial da Valve)
New-Item -ItemType Directory -Force "$env:CS16_DEPS\steamcmd" | Out-Null
Invoke-WebRequest https://steamcdn-a.akamaihd.net/client/installer/steamcmd.zip -OutFile "$env:CS16_DEPS\steamcmd.zip"
Expand-Archive -Force "$env:CS16_DEPS\steamcmd.zip" "$env:CS16_DEPS\steamcmd"

# SDL2 2.32.10 (release oficial, VC dev libs)
Invoke-WebRequest https://github.com/libsdl-org/SDL/releases/download/release-2.32.10/SDL2-devel-2.32.10-VC.zip -OutFile "$env:CS16_DEPS\sdl2.zip"
Expand-Archive -Force "$env:CS16_DEPS\sdl2.zip" "$env:CS16_DEPS\sdl2_tmp"
Move-Item "$env:CS16_DEPS\sdl2_tmp\SDL2-2.32.10" "$env:CS16_DEPS\SDL2"
Remove-Item -Recurse "$env:CS16_DEPS\sdl2_tmp"

Test-Path "$env:CS16_DEPS\SDL2\lib\x64\SDL2.dll"   # deve ser True
```

### Etapa 3 — Assets da Valve (anônimo) e limpeza de binários

```powershell
$sc = "$env:CS16_DEPS\steamcmd\steamcmd.exe"
for ($i = 1; $i -le 2; $i++) {
  & $sc +@sSteamCmdForcePlatformType windows +force_install_dir "$env:CS16_RAW" +login anonymous +app_set_config 90 mod cstrike +app_update 90 validate +quit
  "exit=$LASTEXITCODE"
}
```

A 1ª execução normalmente termina com `exit=7`, porque só atualiza o próprio SteamCMD. A 2ª deve terminar com `exit=0`. Se `$env:CS16_RAW\cstrike` não existir, rode o loop de novo.

```powershell
Copy-Item -Recurse -Force "$env:CS16_RAW\valve"   "$env:CS16_DIR\"
Copy-Item -Recurse -Force "$env:CS16_RAW\cstrike" "$env:CS16_DIR\"
Get-ChildItem $env:CS16_DIR -Recurse -Include *.dll,*.exe,*.so,*.dylib | Remove-Item -Force

# Validação
$bins = (Get-ChildItem $env:CS16_DIR -Recurse -Include *.dll,*.exe,*.so,*.dylib).Count
if ($bins -ne 0) { throw "Ainda existem $bins binários!" }
if (-not (Test-Path "$env:CS16_DIR\cstrike\delta.lst")) { throw "delta.lst não encontrado!" }
"Etapa 3 OK"
```

### Etapa 4 — Código-fonte (commits fixos, para auditoria)

Usar os mesmos commits da instalação de referência garante o mesmo resultado. Para pegar a versão mais nova, pule as linhas `checkout`/`submodule` (e anote os novos hashes).

```powershell
Set-Location $env:CS16_SRC
git clone --recursive https://github.com/FWGS/xash3d-fwgs
git clone --recursive https://github.com/FWGS/cs16-client

git -C xash3d-fwgs checkout c33bd133e3f643eaa71e7786a55e85d8ea474ffb
git -C xash3d-fwgs submodule update --init --recursive
git -C cs16-client checkout 4120cba6ca205bed0e0b5e02a9ed51e08d73b080
git -C cs16-client submodule update --init --recursive

foreach ($r in 'xash3d-fwgs','cs16-client') { "$r " + (git -C $r rev-parse HEAD) }
```

### Etapa 5 — Engine (Xash3D FWGS, x64)

O `waf` precisa do ambiente do MSVC. O `cmd /c` abaixo carrega o `vcvars64.bat` e compila na mesma chamada:

```powershell
$vc = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmd /c "`"$vc`" >nul && cd /d `"$env:CS16_SRC\xash3d-fwgs`" && python waf configure -8 --sdl2=`"$env:CS16_DEPS\SDL2`" --prefix= && python waf build && python waf install --destdir=`"$env:CS16_DIR`""
if ($LASTEXITCODE -ne 0) { throw "Build do Xash3D falhou" }

Copy-Item "$env:CS16_DEPS\SDL2\lib\x64\SDL2.dll" "$env:CS16_DIR\" -Force
Test-Path "$env:CS16_DIR\xash3d.exe", "$env:CS16_DIR\SDL2.dll"   # ambos True
```

A saída esperada termina com `'install' finished successfully` e instala `xash3d.exe`, `xash.dll`, `ref_gl.dll`, `filesystem_stdio.dll` e `menu.dll` na raiz de `cs16`.

#### Etapa 5b — Patch `cl_aimexport` (opcional, para `--source engine` e `ident_engine`)

Se você quiser usar a fonte de medição direta do motor (`--source engine`) e a identificação automática de ganho/latência (`python -m csaim.ident_engine`), aplique o patch incluído neste repositório (`patches/xash3d_aimexport.patch`) **antes** do `waf build` acima (ou reaplique e recompile apenas o `xash3d-fwgs`):

```powershell
git -C "$env:CS16_SRC\xash3d-fwgs" apply "C:\caminho\para\pico-cs-aim\patches\xash3d_aimexport.patch"
```

Depois compile e instale novamente com o mesmo comando da Etapa 5. O patch adiciona o cvar `cl_aimexport` (padrão `0`, desligado); para ativar no console do jogo, digite `cl_aimexport 1` (envia pacotes UDP apenas para `127.0.0.1:27099`).

### Etapa 6 — Cliente, servidor (ReGameDLL), menu e bots (YaPB)

```powershell
$c = "$env:CS16_SRC\cs16-client"
cmake -S $c -B "$c\build" -G "Visual Studio 17 2022" -A x64 -DENABLE_YY_THUNKS=OFF
if ($LASTEXITCODE -ne 0) { throw "configure falhou" }
cmake --build "$c\build" --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw "build falhou" }
cmake --install "$c\build" --config Release --prefix $env:CS16_DIR

Get-ChildItem "$env:CS16_DIR\cstrike\cl_dlls", "$env:CS16_DIR\cstrike\dlls" -Filter *_amd64.dll | Select-Object FullName
```

Devem aparecer 4 DLLs: `client_amd64.dll`, `menu_amd64.dll`, `mp_amd64.dll` e `yapb_amd64.dll`.

> O `configure` acessa a internet para baixar os arquivos `.graph` de navegação dos bots e leva cerca de 1 minuto.

### Etapa 7 — Ativar os bots e criar o atalho

```powershell
# Fazer a engine carregar o YaPB (que carrega o ReGameDLL)
Copy-Item "$env:CS16_DIR\cstrike\liblist.gam" "$env:CS16_DIR\cstrike\liblist.gam.orig" -Force
(Get-Content "$env:CS16_DIR\cstrike\liblist.gam") -replace '^gamedll "dlls\\mp.dll"', 'gamedll "dlls\yapb.dll"' |
  Set-Content "$env:CS16_DIR\cstrike\liblist.gam" -Encoding ASCII
Select-String "$env:CS16_DIR\cstrike\liblist.gam" -Pattern '^gamedll '   # deve mostrar dlls\yapb.dll

# Atalho
@"
@echo off
cd /d "%~dp0"
start "" ".\xash3d.exe" -game cstrike +sv_lan 1 %*
"@ | Set-Content -Path "$env:CS16_DIR\run_offline.bat" -Encoding ASCII
```

O nome `dlls\yapb.dll` é o mesmo usado no Linux: a engine acrescenta sozinha o sufixo `_amd64`.

#### Teste sem interface gráfica (opcional)

Este teste sobe um servidor dedicado por 20 segundos, adiciona 4 bots e mostra as linhas relevantes do log:

```powershell
$p = Start-Process "$env:CS16_DIR\xash3d.exe" -WorkingDirectory $env:CS16_DIR -PassThru -WindowStyle Minimized `
  -ArgumentList '-dedicated','-game','cstrike','-dev','2','-log','+sv_lan','1','+maxplayers','8','+map','de_dust2','+yb_quota','4'
Start-Sleep 20; if (-not $p.HasExited) { Stop-Process $p -Force }
Select-String "$env:CS16_DIR\engine.log" -Pattern 'YaPB v|ReGameDLL version|Spawn Server|Connecting Bot'
```

Saída esperada:

```
YaPB v4.8.1432 successfully loaded for game: Counter-Strike v1.6 @ Xash3D FWGS.
ReGameDLL version: 5.30.0.884-dev
Spawn Server: de_dust2
Connecting Bot...
```

Avisos como `non-existent cvar "yb_..."`, `Unable to open Vistable/Pathmatrix/Practice file` e `yb_quota differs from the stored in the config` são normais. Os arquivos de treino dos bots são gerados durante as partidas.

### Etapa 8 — Bloqueio de rede no Firewall (requer Administrador)

Abra o **PowerShell como Administrador** e rode:

```powershell
$exe = "$env:USERPROFILE\cs16\xash3d.exe"
New-NetFirewallRule -DisplayName "CS16_Offline_Block_Out" -Direction Outbound -Program $exe -Action Block
New-NetFirewallRule -DisplayName "CS16_Offline_Block_In"  -Direction Inbound  -Program $exe -Action Block
Get-NetFirewallRule -DisplayName 'CS16_Offline_*' | Select-Object DisplayName, Enabled, Direction, Action
```

Para desfazer: `Remove-NetFirewallRule -DisplayName 'CS16_Offline_*'`.

O bloqueio vale só para o executável do jogo. Partidas locais com bots funcionam normalmente, porque cliente e servidor rodam no mesmo processo.

### Etapa 9 — Limpeza (opcional)

```powershell
Remove-Item -Recurse -Force "$env:CS16_RAW"                       # assets brutos (já copiados)
Remove-Item -Recurse -Force "$env:CS16_SRC\cs16-client\build"     # objetos do build
Remove-Item -Recurse -Force "$env:CS16_SRC\xash3d-fwgs\build"
```

Guarde o código-fonte se quiser recompilar ou auditar depois. Os arquivos `.pdb` em `cs16` (símbolos de depuração) também podem ser apagados.

---

## 3. Jogar

```
%USERPROFILE%\cs16\run_offline.bat
```

- No menu, use **Create Server** (partida LAN) e escolha o mapa. Os bots entram automaticamente (o padrão do YaPB é 9 bots).
- Pelo console (tecla `~`):
  - `yb add`: adiciona um bot.
  - `yb kick`: remove um bot.
  - `yb_quota 6`: define a quantidade de bots.
  - `yb menu`: abre o menu de bots.
- Configurações do YaPB: `cstrike\addons\yapb\conf\` (dentro do `extras.pk3`; para alterar, copie o arquivo para a mesma pasta fora do `.pk3`).

## 4. Solução de problemas

| Sintoma | Causa e solução |
|---|---|
| `cmake` não é reconhecido | O PATH não foi atualizado: feche e reabra o PowerShell. Alternativa: `$env:Path = "C:\Program Files\CMake\bin;$env:Path"`. |
| CMake/winget parado em "Iniciando a instalação" | Há outro instalador MSI rodando (normalmente o VS Build Tools) ou um pedido de permissão de administrador escondido atrás de outra janela. |
| SteamCMD sai com código 7 | Normal na 1ª execução (ele se atualiza). Rode de novo. |
| `waf configure` não encontra o compilador | O `vcvars64.bat` não foi carregado. Use exatamente o `cmd /c "...vcvars64.bat && ..."` da Etapa 5. |
| `Configuring SDL2 by path: no` | Caminho errado: `--sdl2` precisa apontar para a pasta que contém `include\` e `lib\x64\`. |
| Jogo abre, mas `yb` não existe no console | O `liblist.gam` ainda aponta para `dlls\mp.dll`. Refaça a Etapa 7. |
| Erro de DLL ao abrir o jogo | Confira se `SDL2.dll` está na raiz de `cs16` e se todas as DLLs são x64 (não misture builds Win32 com a engine 64-bit). |
| Tela preta ou erro de vídeo | Atualize o driver de vídeo. Para testar outro renderer: `run_offline.bat -ref gl` (ou `-ref soft`). |

## 5. Garantias e limites

- **Nenhuma conta Steam** é usada: só `+login anonymous`.
- **Nenhum executável de terceiros em `cs16\`:** tudo foi compilado localmente, menos a `SDL2.dll` oficial. Para conferir:
  ```powershell
  Get-ChildItem "$env:USERPROFILE\cs16" -Recurse -Include *.dll,*.exe | Select-Object FullName, LastWriteTime
  ```
- **Assets da Valve:** são propriedade da Valve, para uso pessoal. Não redistribua a pasta `cs16`.
- **O que acessa a internet:** só a instalação (winget, SteamCMD, GitHub e o script de `.graph` do YaPB). O jogo, rodando com `+sv_lan 1` e com o firewall da Etapa 8, não tem acesso à rede.
