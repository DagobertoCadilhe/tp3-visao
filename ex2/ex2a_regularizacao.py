from pathlib import Path
import time
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parent
DADOS = RAIZ.parent / "dados" / "traffic_scenes"
SAIDA = RAIZ / "saida"
SAIDA.mkdir(exist_ok=True)
CLASSES = ["highway", "intersection", "parking", "school_zone", "construction"]
IMG = (96, 128)
SEED = 42
VARIANTES = {"baseline": (False, False), "dropout_0.5": (True, False),
             "batchnorm": (False, True), "dropout+batchnorm": (True, True)}


def datasets(batch=16):
    def carregar(split, embaralhar):
        return tf.keras.utils.image_dataset_from_directory(
            DADOS / split, class_names=CLASSES, image_size=IMG, label_mode="int",
            batch_size=batch, shuffle=embaralhar, seed=SEED if embaralhar else None,
            verbose=False).prefetch(tf.data.AUTOTUNE)
    return carregar("train", True), carregar("val", False), carregar("test", False)


def cnn(dropout, batchnorm):
    """Mesma CNN nas 4 variantes; so Dropout e BatchNorm mudam."""
    ent = tf.keras.Input(shape=(*IMG, 3))
    x = tf.keras.layers.Rescaling(1 / 255)(ent)
    for n in (16, 32, 48):
        x = tf.keras.layers.Conv2D(n, 3, padding="same")(x)
        if batchnorm:
            x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    if dropout:
        x = tf.keras.layers.Dropout(.5)(x)
    sai = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    m = tf.keras.Model(ent, sai)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
    return m


linhas, historicos = [], {}
for nome, (drop, bn) in VARIANTES.items():
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)                 # mesma inicializacao para comparar
    treino, val, teste = datasets()
    modelo = cnn(drop, bn)
    parada = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, min_delta=1e-4,
                                              restore_best_weights=True)
    print(f"\n=== {nome} ===")
    t0 = time.perf_counter()
    h = modelo.fit(treino, validation_data=val, epochs=30, callbacks=[parada], verbose=2).history
    seg = time.perf_counter() - t0
    melhor = int(np.argmin(h["val_loss"]))               # epoca de convergencia = menor val_loss
    _, acc_teste = modelo.evaluate(teste, verbose=0)
    historicos[nome] = h
    linhas.append((nome, max(h["val_accuracy"]), acc_teste, melhor + 1,
                   h["accuracy"][melhor] - h["val_accuracy"][melhor], len(h["loss"]), seg))

print(f"\n{'Variante':<19}| {'Val acc pico':>12} | {'Test acc':>8} | {'Ep. conv.':>9} | "
      f"{'Gap tr-val':>10} | {'Epocas':>6} | {'Tempo(s)':>8}")
print("-" * 90)
for n, vp, ta, ep, gap, ne, s in linhas:
    print(f"{n:<19}| {vp:>12.3f} | {ta:>8.3f} | {ep:>9} | {gap:>+10.3f} | {ne:>6} | {s:>8.1f}")

plt.figure(figsize=(9, 5))
for nome, h in historicos.items():
    plt.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], marker=".", label=nome)
plt.xlabel("Epoca"); plt.ylabel("Loss de validacao"); plt.title("Ablacao: loss de validacao das 4 variantes")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(SAIDA / "val_loss_4_variantes.png", dpi=140)
print("\nGrafico salvo em:", SAIDA / "val_loss_4_variantes.png")

# Comentario (qual combinacao generaliza melhor): ver relatorio, secao 2.
plt.show()
