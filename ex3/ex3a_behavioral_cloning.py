from pathlib import Path
import argparse
# TensorFlow importado ANTES do MetaDrive: no Windows o Panda3D carrega DLLs proprias
# e, se vier primeiro, o TensorFlow pode falhar com "DLL load failed".
import tensorflow as tf
import cv2
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
SAIDA = RAIZ / "saida"
SAIDA.mkdir(exist_ok=True)
MAPA = "SCSCS"                     # S = reta, C = curva
LARG, ALT = 160, 96


def criar_ambiente(render=False, horizonte=500):
    from metadrive import MetaDriveEnv
    from metadrive.component.sensors.rgb_camera import RGBCamera
    return MetaDriveEnv({
        "use_render": render, "image_observation": True, "norm_pixel": False, "stack_size": 1,
        "sensors": {"rgb_camera": (RGBCamera, LARG, ALT)},
        "vehicle_config": {"image_source": "rgb_camera"},
        "map": MAPA, "traffic_density": 0.05, "horizon": horizonte,
        "num_scenarios": 2000, "start_seed": 0, "log_level": 50,
        "out_of_road_done": True, "crash_vehicle_done": False, "crash_object_done": False,
    })


def frame(obs):
    """Ultimo frame da observacao, uint8 (H, W, 3). Mesma ordem de canais no treino e na inferencia."""
    img = np.asarray(obs["image"])
    if img.ndim == 4:
        img = img[..., -1]
    return np.ascontiguousarray(np.clip(img[..., :3], 0, 255).astype(np.uint8))


def acao_perito(veiculo):
    """Perito = politica PPO pre-treinada que vem com o MetaDrive."""
    from metadrive.examples import expert
    return np.clip(np.asarray(expert(veiculo, deterministic=True), np.float32)[:2], -1, 1)


# ---------------------------------------------------------------- (1) coleta
def coletar(n=2000, semente=360):
    env = criar_ambiente(horizonte=400)
    X, Y, ep = [], [], []
    k = 0
    try:
        obs, _ = env.reset(seed=semente)
        while len(X) < n:
            a = acao_perito(env.agent)
            X.append(frame(obs)); Y.append(a); ep.append(k)       # par (frame, acao)
            obs, _, fim, trunc, _ = env.step(a)
            if fim or trunc:
                k += 1
                obs, _ = env.reset(seed=semente + k)
    finally:
        env.close()
    print(f"Coletados {len(X)} pares (frame, [steering, aceleracao]) em {k + 1} episodios")
    return np.asarray(X, np.uint8), np.asarray(Y, np.float32), np.asarray(ep)


# ---------------------------------------------------------------- (2) CNN do Ex1b + treino
def construir_cnn():
    """CNN de regressao do Ex1b: 3 blocos Conv2D+BN+MaxPool, Dense com Dropout 0,3 e 0,5,
    saida linear. Aqui com 2 saidas (steering e aceleracao) em vez de 1."""
    import tensorflow as tf
    ent = tf.keras.Input(shape=(ALT, LARG, 3))
    x = tf.keras.layers.Rescaling(1 / 255)(ent)
    for f in (32, 64, 128):
        x = tf.keras.layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(.30)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(.50)(x)
    sai = tf.keras.layers.Dense(2, activation="linear")(x)
    m = tf.keras.Model(ent, sai)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return m


def treinar(X, Y, ep, caminho):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    # Split por EPISODIO: frames vizinhos (quase iguais) nao caem em treino e validacao
    eps = np.unique(ep); np.random.default_rng(123).shuffle(eps)
    val = np.isin(ep, eps[:max(1, int(np.ceil(.2 * len(eps))))])
    m = construir_cnn()
    m.fit(X[~val], Y[~val], validation_data=(X[val], Y[val]), epochs=20, batch_size=32, verbose=2,
          callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                     tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=4, min_lr=1e-6)])
    m.save(caminho)
    print("Modelo salvo em:", caminho)


# ---------------------------------------------------------------- (3) avaliacao
def avaliar(tipo, modelo=None, episodios=5, semente=900, render=False, mostrar=False):
    env = criar_ambiente(render=render)
    linhas = []
    try:
        for e in range(episodios):
            obs, _ = env.reset(seed=semente + e)
            dist, passos, na_faixa, colisoes, colidindo = 0.0, 0, 0, 0, False
            pos = np.asarray(env.agent.position, np.float32)
            while True:
                if tipo == "aleatoria":
                    a = env.action_space.sample()
                elif tipo == "perito":
                    a = acao_perito(env.agent)
                else:                                              # BC: CNN substitui a acao
                    a = np.clip(modelo.predict(frame(obs)[None], verbose=0)[0], -1, 1)
                obs, _, fim, trunc, info = env.step(a)
                novo = np.asarray(env.agent.position, np.float32)
                dist += float(np.linalg.norm(novo - pos)); pos = novo
                passos += 1
                na_faixa += int(bool(getattr(env.agent, "on_lane", False)))
                bateu = any(bool(info.get(k, False)) for k in
                            ("crash", "crash_vehicle", "crash_object", "crash_building", "crash_human"))
                colisoes += int(bateu and not colidindo)           # conta o inicio de cada colisao
                colidindo = bateu
                if mostrar:                                        # feed da camera com a acao da CNN
                    vis = cv2.resize(frame(obs), (640, 384), interpolation=cv2.INTER_NEAREST)
                    cv2.putText(vis, f"BC ep {e+1} | steer {a[0]:+.2f} acel {a[1]:+.2f} | {dist:.0f} m",
                                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
                    cv2.imshow("MetaDrive - agente BC", vis)
                    cv2.waitKey(1)
                if fim or trunc:
                    break
            linhas.append({"politica": tipo, "episodio": e + 1, "distancia_m": round(dist, 1),
                           "colisoes": colisoes, "permanencia_faixa": round(na_faixa / max(passos, 1), 3),
                           "passos": passos, "chegou_destino": bool(info.get("arrive_dest", False))})
            print(linhas[-1])
    finally:
        env.close()
        if mostrar:
            cv2.destroyAllWindows()
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true", help="abre a janela 3D do MetaDrive na avaliacao BC")
    ap.add_argument("--sem-janela", action="store_true", help="nao mostra o feed (maquinas sem tela)")
    args = ap.parse_args()

    dados = SAIDA / "demonstracoes_2000.npz"
    if not dados.exists():
        X, Y, ep = coletar(2000)
        np.savez_compressed(dados, images=X, actions=Y, episode_ids=ep)
    d = np.load(dados)
    print("Dataset:", d["images"].shape, d["actions"].shape)

    modelo_path = SAIDA / "modelo_bc.keras"
    if not modelo_path.exists():
        treinar(d["images"], d["actions"], d["episode_ids"], modelo_path)

    import tensorflow as tf
    modelo = tf.keras.models.load_model(modelo_path)              # (3) carrega o modelo treinado

    tabela = pd.concat([avaliar("aleatoria"), avaliar("perito"),
                        avaliar("bc", modelo, render=args.render, mostrar=not args.sem_janela)],
                       ignore_index=True)
    tabela.to_csv(SAIDA / "metricas_5_episodios.csv", index=False)
    print("\nCSV:", SAIDA / "metricas_5_episodios.csv")
    print("\nCOMPARACAO (media dos 5 episodios)")
    print(tabela.groupby("politica", sort=False)[["distancia_m", "colisoes", "permanencia_faixa", "passos"]]
          .mean().round(3).to_string())
