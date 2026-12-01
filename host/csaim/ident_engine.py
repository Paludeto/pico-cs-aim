"""Identificacao do ganho REAL da planta (mouse -> mira) e da latencia, usando o
modo IDENTIFICACAO do firmware + os angulos de visao exportados pelo motor.

A Pico injeta a excitacao conhecida (degrau +A, degrau -A, PRBS7 de 127 chips de
20 ms, nos dois eixos) e a telemetria informa as contagens enviadas a cada 5 ms.
O Xash3D modificado (`cl_aimexport 1`) informa yaw/pitch de cada quadro. Ajusta:

    angulo(t) = a + k * contagens_acumuladas(t - L)

por eixo, varrendo L. k em graus/contagem vira px/contagem no centro da tela
(o `--plant-gain` do csaim) e L vira o `--latency`. Rodando com varias
amplitudes, k constante indica planta linear; k crescendo com a amplitude
indica aceleracao de ponteiro do Windows (use `m_rawinput 1`).

Uso (a partir de host/, jogo em foco, vivo, BOOTSEL habilitado, nao mexa no mouse):
  python -m csaim.ident_engine --port COM5
  python -m csaim.ident_engine --port COM5 --amps 2,4,8,16 --out ident.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time

import numpy as np
import serial

from common import protocol as P
from .engine_src import AIMX_PORT, EngineDetector

PITCH_LIMIT = 85.0      # o jogo trava o pitch em ~89 graus: amostras perto disso nao valem


def _wrap180(a: np.ndarray) -> np.ndarray:
    return (a + 180.0) % 360.0 - 180.0


def run_once(ser, eng: EngineDetector, amp: int, timeout: float = 8.0):
    """Roda UMA identificacao com amplitude `amp`. Devolve (telemetria, angulos)."""
    parser = P.FrameParser()
    ser.write(P.pack_set_mode(P.MODE_OFF))
    time.sleep(0.15)
    ser.reset_input_buffer()
    ser.write(P.pack_set_param(P.P_ID_AMP, P.to_raw(P.P_ID_AMP, amp)))
    eng.poll()
    tel, ang = [], []
    t0 = time.perf_counter()
    ser.write(P.pack_set_mode(P.MODE_IDENT))
    started = done = False
    while time.perf_counter() - t0 < timeout:
        data = ser.read(4096)
        now = time.perf_counter()
        if data:
            for ftype, payload in parser.feed(data):
                if ftype != P.T_TELEM:
                    continue
                d = P.unpack_telem(payload)
                tel.append((now, d["t_us"], d["state"], d["enabled"], d["u_x"], d["u_y"], d["ident_done"]))
                if d["state"] == P.MODE_IDENT:
                    started = True
                if started and d["ident_done"]:
                    done = True
        if eng.poll():
            p = eng.pkt
            ang.append((eng.pkt_t, p["angles"][0], p["angles"][1], p["fov_x"], p["fov_y"], p["vp"][0], p["vp"][1]))
        if done:
            break
        time.sleep(0.0005)
    ser.write(P.pack_set_mode(P.MODE_OFF))
    if not started:
        raise SystemExit("a Pico nao entrou em IDENTIFICACAO: o BOOTSEL esta habilitado? (telemetria enabled=0)")
    if not done:
        raise SystemExit("identificacao nao terminou no tempo esperado")
    return tel, ang


def fit_axis(t_tel, cum, t_ang, angle, lags_ms=range(0, 81)):
    """Melhor (L, k, a, rms, r2) para angulo = a + k * cum(t - L)."""
    best = None
    var = float(np.var(angle)) or 1e-9
    for L in lags_ms:
        c = np.interp(t_ang - L / 1000.0, t_tel, cum)
        A = np.column_stack([np.ones_like(c), c])
        sol, *_ = np.linalg.lstsq(A, angle, rcond=None)
        res = angle - A @ sol
        rms = float(np.sqrt(np.mean(res ** 2)))
        if best is None or rms < best[3]:
            best = (L, float(sol[1]), float(sol[0]), rms, 1.0 - rms ** 2 / var)
    return best


def analyze(tel, ang):
    tel = np.array([r for r in tel if r[2] == P.MODE_IDENT or r[6]], dtype=float)
    ang = np.array(ang, dtype=float)
    # relogio da Pico -> relogio do host: menor atraso observado (USB CDC ~1 ms)
    t_pico = tel[:, 1] / 1e6
    t_pico = np.unwrap(t_pico * 2 * math.pi / 4294.967296) * 4294.967296 / (2 * math.pi)
    offset = float(np.min(tel[:, 0] - t_pico))
    t_tel = t_pico + offset
    cum_x = np.cumsum(tel[:, 4])
    cum_y = np.cumsum(tel[:, 5])
    m = (ang[:, 0] >= t_tel[0] - 0.05) & (ang[:, 0] <= t_tel[-1] + 0.3)
    ang = ang[m]
    t_ang = ang[:, 0]
    yaw = np.unwrap(np.radians(ang[:, 2]))
    yaw = np.degrees(yaw)
    pitch = ang[:, 1]
    out = {"n_tel": int(len(tel)), "n_ang": int(len(ang)), "counts_peak": int(np.max(np.abs(cum_x)))}
    out["yaw"] = fit_axis(t_tel, cum_x, t_ang, yaw)
    clip = np.where(np.abs(pitch) >= PITCH_LIMIT)[0]
    end = clip[0] if len(clip) else len(pitch)
    out["pitch_samples"] = int(end)
    out["pitch"] = fit_axis(t_tel, cum_y, t_ang[:end], pitch[:end]) if end > 50 else None
    fx, fy, vw, vh = np.median(ang[:, 3]), np.median(ang[:, 4]), np.median(ang[:, 5]), np.median(ang[:, 6])
    out["px_per_deg_x"] = float(vw / 2 / math.tan(math.radians(fx) / 2) * math.pi / 180)
    out["px_per_deg_y"] = float(vh / 2 / math.tan(math.radians(fy) / 2) * math.pi / 180)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--amps", default="2,4,8", help="amplitudes (contagens/ms, 1..20) separadas por virgula")
    ap.add_argument("--engine-port", type=int, default=AIMX_PORT)
    ap.add_argument("--settle", type=float, default=1.0, help="pausa entre rodadas (s)")
    ap.add_argument("--out", default="", help="salva o resultado em JSON")
    ap.add_argument("--raw-prefix", default="", help="salva telemetria e angulos crus (CSV)")
    a = ap.parse_args(argv)

    amps = [max(1, min(20, int(v))) for v in a.amps.split(",") if v.strip()]
    ser = serial.Serial(a.port, 115200, timeout=0, write_timeout=0.2)

    class _Cfg:
        team, aim_mode, max_dist = "all", "chest", 0
    eng = EngineDetector(_Cfg(), a.engine_port)
    t_wait = time.perf_counter()
    while not eng.poll():
        if time.perf_counter() - t_wait > 3.0:
            raise SystemExit("sem pacotes do motor: o jogo esta aberto com cl_aimexport 1?")
        time.sleep(0.01)

    print("Deixe o jogo em FOCO e NAO mexa no mouse. A mira vai girar sozinha ~4 s por rodada.")
    for k in (3, 2, 1):
        print(f"  comecando em {k}...", flush=True)
        time.sleep(1.0)

    results = []
    try:
        for amp in amps:
            tel, ang = run_once(ser, eng, amp)
            r = analyze(tel, ang)
            r["amp"] = amp
            results.append(r)
            if a.raw_prefix:
                with open(f"{a.raw_prefix}_a{amp}_tel.csv", "w", newline="") as f:
                    csv.writer(f).writerows([("t_host", "t_us", "state", "enabled", "u_x", "u_y", "ident_done")] + tel)
                with open(f"{a.raw_prefix}_a{amp}_ang.csv", "w", newline="") as f:
                    csv.writer(f).writerows([("t_host", "pitch", "yaw", "fov_x", "fov_y", "vw", "vh")] + ang)
            Ly, ky, _, rmsy, r2y = r["yaw"]
            gx = abs(ky) * r["px_per_deg_x"]
            line = (f"A={amp:2d}: yaw k={ky:+.5f} graus/cont ({gx:.3f} px/cont) L={Ly} ms "
                    f"R2={r2y:.4f} rms={rmsy:.2f} graus")
            if r["pitch"]:
                Lp, kp, _, rmsp, r2p = r["pitch"]
                line += (f" | pitch k={kp:+.5f} ({abs(kp) * r['px_per_deg_y']:.3f} px/cont) L={Lp} ms R2={r2p:.4f}")
            else:
                line += " | pitch: travou no limite, use amplitude menor"
            print(line, flush=True)
            time.sleep(a.settle)
    finally:
        try:
            ser.write(P.pack_set_mode(P.MODE_OFF))
        except Exception:
            pass
        ser.close()

    if not results:
        return
    # Filtra rodadas invalidas (ex.: janela do jogo sem foco -> k~0 ou R2 baixo)
    valid_runs = [r for r in results if r["yaw"][4] >= 0.90 and abs(r["yaw"][1]) >= 1e-4]
    for r in results:
        if r not in valid_runs:
            print(f"AVISO: rodada A={r['amp']} descartada (k={r['yaw'][1]:+.5f}, R2={r['yaw'][4]:.4f} "
                  f"— janela sem foco ou sem movimento).")
    use = valid_runs if valid_runs else results
    g = [abs(r["yaw"][1]) * r["px_per_deg_x"] for r in use]
    L = [r["yaw"][0] for r in use]
    summary = {
        "plant_gain_px_per_count": float(np.median(g)),
        "latency_ms": int(round(float(np.median(L)))),
        "gain_spread": float((max(g) - min(g)) / np.median(g)) if len(g) > 1 else 0.0,
        "valid_runs": len(valid_runs),
        "runs": results,
    }
    print(f"\nRESULTADO ({len(valid_runs)}/{len(results)} rodadas validas): "
          f"--plant-gain {summary['plant_gain_px_per_count']:.3f} --latency {summary['latency_ms']}")
    if not valid_runs:
        print("ERRO: nenhuma rodada valida (R2 >= 0.90 e |k| >= 1e-4). Deixe o CS em foco, vivo, com m_rawinput 1.")
    elif len(valid_runs) > 1 and summary["gain_spread"] > 0.15:
        print(f"ATENCAO: o ganho varia {100 * summary['gain_spread']:.0f}% entre amplitudes -> planta NAO linear "
              f"(aceleracao do ponteiro?). Confira m_rawinput 1 / m_customaccel 0.")
    else:
        print(f"planta linear: ganho varia so {100 * summary['gain_spread']:.0f}% entre amplitudes.")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"salvo em {a.out}")


if __name__ == "__main__":
    main()
