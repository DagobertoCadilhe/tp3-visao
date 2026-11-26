from pathlib import Path
import argparse
import csv
import gymnasium as gym
import highway_env
import numpy as np
import matplotlib.pyplot as plt
from simple_pid import PID

try:
    gym.register_envs(highway_env)
except Exception:
    pass

RAIZ = Path(__file__).resolve().parent
SAIDA = RAIZ / "saida"
SAIDA.mkdir(exist_ok=True)
V_ALVO = 22.0                                # m/s

# 3 conjuntos de ganhos (Kp, Ki, Kd) do PID lateral, mesmo cenario e mesma perturbacao.
# Metodologia: partir de P baixo, subir Kp ate a resposta ficar rapida, usar Kd para
# amortecer e Ki pequeno so para erro residual; comparar por metricas, nao so pela curva.
GANHOS = {"Lento": (0.05, 0.000, 0.02),          # ganhos baixos: corrige devagar e com sobressinal
          "Equilibrado": (0.20, 0.000, 0.08),    # PD: corrige rapido sem oscilar
          "Agressivo": (0.38, 0.004, 0.20)}      # ganhos altos + I: oscila/instavel
# Perturbacao inicial de cada episodio de validacao: (deslocamento m, angulo graus)
PERTURBACOES = {201: (0.65, 2.0), 202: (-0.90, -3.0), 203: (1.20, 1.0)}


def criar_ambiente(render=False):
    cfg = {"action": {"type": "ContinuousAction", "acceleration_range": [-5.0, 5.0],
                      "steering_range": [-np.pi / 3, np.pi / 3],
                      "longitudinal": True, "lateral": True, "clip": True},
           "lanes_count": 4, "vehicles_count": 0, "controlled_vehicles": 1, "initial_lane_id": 1,
           "duration": 60, "simulation_frequency": 15, "policy_frequency": 5, "offroad_terminal": False}
    return gym.make("highway-v0", config=cfg, render_mode="human" if render else None)


def desvio_lateral(base, faixa_ref):
    """Coordenada lateral do carro no referencial da faixa (0 = centro da faixa)."""
    faixa = base.road.network.get_lane(faixa_ref)
    _, lat = faixa.local_coordinates(base.vehicle.position)
    return float(lat)


def perturbar(base, desloc=0.65, graus=2.0):
    """Tira o carro do centro (0,65 m e 2 graus) para ver a resposta do controlador."""
    carro = base.vehicle
    faixa = base.road.network.get_lane(carro.lane_index)
    s, _ = faixa.local_coordinates(carro.position)
    carro.position = faixa.position(s, desloc)
    carro.heading = faixa.heading_at(s) + np.deg2rad(graus)


def rodar(ganhos, seed, passos=200, render=False, pert=(0.65, 2.0)):
    env = criar_ambiente(render)
    env.reset(seed=seed)
    base = env.unwrapped
    faixa_ref = base.vehicle.lane_index
    perturbar(base, *pert)
    dt = 1.0 / base.config["policy_frequency"]
    # output_limits: satura o comando E limita o termo integral (anti-windup do simple-pid)
    pid_lat = PID(*ganhos, setpoint=0.0, sample_time=None, output_limits=(-0.8, 0.8))
    pid_vel = PID(0.15, 0.015, 0.01, setpoint=V_ALVO, sample_time=None, output_limits=(-1, 1))
    t, desv = [], []
    for k in range(passos):
        e = desvio_lateral(base, faixa_ref)
        steer = float(pid_lat(e, dt=dt))
        acel = float(pid_vel(base.vehicle.speed, dt=dt))
        t.append(k * dt); desv.append(e)                     # erro visto pelo PID neste step
        env.step(np.array([acel, steer], np.float32))        # ordem: [aceleracao, direcao]
        if base.vehicle.crashed:
            break
    env.close()
    return np.array(t), np.array(desv)


def metricas(d):
    return float(np.mean(np.abs(d))), float(np.max(np.abs(d))), float(np.std(d))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--render", action="store_true")
    render = ap.parse_args().render

    # 1) Sintonia: 3 conjuntos de ganhos, mesmo episodio (seed 190)
    print("SINTONIA (seed 190, 200 steps)")
    print(f"{'Config':<14}| {'Kp':>5} {'Ki':>6} {'Kd':>5} | {'medio':>7} | {'max':>7} | {'dp':>7}")
    escores, respostas = {}, {}
    for nome, g in GANHOS.items():
        t, d = rodar(g, seed=190)
        respostas[nome] = (t, d)
        med, mx, dp = metricas(d)
        escores[nome] = med + .15 * dp + .05 * mx                # escore combinado (menor = melhor)
        print(f"{nome:<14}| {g[0]:>5.2f} {g[1]:>6.3f} {g[2]:>5.2f} | {med:>7.4f} | {mx:>7.4f} | {dp:>7.4f}")

    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for a, (nome, (t, d)) in zip(axs, respostas.items()):
        a.plot(t, d); a.axhline(0, color="k", ls="--", lw=.8)
        a.set_title(f"{nome}: Kp={GANHOS[nome][0]}, Ki={GANHOS[nome][1]}, Kd={GANHOS[nome][2]}")
        a.set_ylim(-3.6, 3.6) if np.abs(d).max() > 1 else None
        a.set_ylabel("Desvio lateral (m)"); a.grid(alpha=.3)
    axs[-1].set_xlabel("Tempo (s)")
    fig.tight_layout(); fig.savefig(SAIDA / "resposta_3_sintonias.png", dpi=130)

    # 2) 3 episodios de 200 steps com os melhores ganhos
    melhor = min(escores, key=escores.get)
    print(f"\nMelhores ganhos: {melhor} {GANHOS[melhor]}")
    linhas = []
    for ep, seed in enumerate((201, 202, 203), start=1):
        t, d = rodar(GANHOS[melhor], seed=seed, render=render, pert=PERTURBACOES[seed])
        med, mx, dp = metricas(d)
        linhas.append({"episodio": ep, "perturbacao_m_graus": PERTURBACOES[seed], "passos": len(d), "desvio_medio_m": round(med, 4),
                       "desvio_max_m": round(mx, 4), "desvio_padrao_m": round(dp, 4)})
    print(f"\n{'Episodio':<9}| {'perturb.':>12} | {'passos':>6} | {'medio (m)':>9} | {'max (m)':>8} | {'dp (m)':>7}")
    for r in linhas:
        print(f"{r['episodio']:<9}| {str(r['perturbacao_m_graus']):>12} | {r['passos']:>6} | {r['desvio_medio_m']:>9.4f} | "
              f"{r['desvio_max_m']:>8.4f} | {r['desvio_padrao_m']:>7.4f}")
    with open(SAIDA / "metricas_3_episodios.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)
    print("\nCSV e grafico em:", SAIDA)

    # Comentario sobre wind-up integral: ver relatorio, secao 4.
    plt.show()
