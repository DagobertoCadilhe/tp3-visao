from pathlib import Path
import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parent
DADOS = RAIZ.parent / "dados" / "udacity"
SAIDA = RAIZ / "saida"
SAIDA.mkdir(exist_ok=True)
# Faixas de steering usadas para estratificar e balancear (9 bins)
EDGES = [-1, -.75, -.50, -.25, -.10, .10, .25, .50, .75, 1.00001]
NOMES_BINS = [f"[{a:+.2f},{b:+.2f})" for a, b in zip(EDGES[:-1], EDGES[1:])]


def ler_imagem(caminho):
    # imdecode + fromfile: funciona no Windows com acento no caminho
    img = cv2.imdecode(np.fromfile(str(caminho), np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocessar(img):
    """Remove ceu (topo) e capo (base) e redimensiona para a entrada da CNN (160x96)."""
    h = img.shape[0]
    return cv2.resize(img[int(h * .12):int(h * .92), :], (160, 96), interpolation=cv2.INTER_AREA)


def carregar():
    X, y = [], []
    with open(DADOS / "driving_log.csv", newline="", encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            img = ler_imagem(DADOS / "IMG" / Path(linha["center"]).name)
            if img is not None:
                X.append(preprocessar(img))
                y.append(float(linha["steering"]))
    return np.asarray(X, np.uint8), np.asarray(y, np.float32)


def bins(y):
    return np.digitize(y, EDGES[1:-1])


def split_estratificado(y, seed=42):
    """70/15/15 estratificado pelos bins de steering (variavel continua -> faixas)."""
    idx = np.arange(len(y))
    tr, temp = train_test_split(idx, test_size=.30, random_state=seed, stratify=bins(y))
    va, te = train_test_split(temp, test_size=.50, random_state=seed, stratify=bins(y)[temp])
    return tr, va, te


def balancear(y, seed=42):
    """Undersampling: cada bin fica com o tamanho do bin menos frequente."""
    b = bins(y)
    grupos = [np.where(b == k)[0] for k in np.unique(b)]
    alvo = min(len(g) for g in grupos)
    rng = np.random.default_rng(seed)
    escolhidos = np.concatenate([rng.choice(g, alvo, replace=False) for g in grupos])
    rng.shuffle(escolhidos)
    return escolhidos


def augmentar(img, steering, rng):
    """Flip (inverte steering), brilho aleatorio, sombra sintetica e recorte aleatorio."""
    out, ang = img.copy(), float(steering)
    if rng.random() < .5:                                    # flip horizontal
        out, ang = cv2.flip(out, 1), -ang                    # curva muda de lado -> sinal inverte
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)               # brilho: fator 0,7 a 1,3 no canal V
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(.70, 1.30), 0, 255).astype(np.uint8)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if rng.random() < .5:                                    # sombra: poligono escurecido a 60%
        h, w = out.shape[:2]
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, np.array([[(int(w*.1), int(h*.25)), (int(w*.7), int(h*.2)),
                                   (int(w*.95), h), (int(w*.35), h)]], np.int32), 255)
        out[m > 0] = (out[m > 0] * .60).astype(np.uint8)
    top = int(rng.uniform(0, .12) * out.shape[0])            # recorte: mantem a regiao inferior (pista)
    return cv2.resize(out[top:], (160, 96), interpolation=cv2.INTER_AREA), ang


def contagem(y):
    return np.bincount(bins(y), minlength=len(NOMES_BINS))


if __name__ == "__main__":
    X, y = carregar()
    print(f"Frames carregados: {len(y)} | entrada da CNN: {X.shape[1:]}")

    # 1) Split 70/15/15 estratificado
    tr, va, te = split_estratificado(y)
    print("\nSPLIT 70/15/15")
    for nome, ids in (("treino", tr), ("validacao", va), ("teste", te)):
        print(f"  {nome:<10} {len(ids):>5} ({100*len(ids)/len(y):5.1f}%) | media steering {y[ids].mean():+.3f}")
    assert len(set(tr) & set(va)) == len(set(tr) & set(te)) == len(set(va) & set(te)) == 0, "vazamento"
    print("  sem sobreposicao entre os conjuntos")
    print("\n  Proporcao por bin (treino / val / teste):")
    for k, nome in enumerate(NOMES_BINS):
        p = [100 * np.mean(bins(y[ids]) == k) for ids in (tr, va, te)]
        print(f"   {nome}  {p[0]:5.1f}% / {p[1]:5.1f}% / {p[2]:5.1f}%")

    # 2) Balanceamento SO no treino (validacao e teste mantem a distribuicao real)
    sel = balancear(y[tr])
    y_bal = y[tr][sel]
    antes, depois = contagem(y[tr]), contagem(y_bal)
    print("\nHISTOGRAMA DO TREINO (amostras por bin)")
    print(f"   {'bin':<16} {'antes':>6} {'depois':>7}")
    for nome, a, d in zip(NOMES_BINS, antes, depois):
        print(f"   {nome:<16} {a:>6} {d:>7}")
    print(f"   {'total':<16} {antes.sum():>6} {depois.sum():>7}")

    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    axs[0].hist(y[tr], bins=EDGES, edgecolor="black"); axs[0].set_title(f"Treino antes ({len(tr)})")
    axs[1].hist(y_bal, bins=EDGES, edgecolor="black", color="tab:green"); axs[1].set_title(f"Treino balanceado ({len(y_bal)})")
    for a in axs:
        a.set_xlabel("Steering (normalizado)"); a.set_ylabel("Amostras"); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(SAIDA / "histogramas_balanceamento.png", dpi=120)

    # 3) Grid 4x6 com amostras aumentadas (rotulo original -> rotulo apos augmentation)
    rng = np.random.default_rng(18)
    amostras = rng.choice(tr[sel], 24, replace=False)
    fig2, axs2 = plt.subplots(4, 6, figsize=(15, 8))
    for a, i in zip(axs2.flat, amostras):
        img, ang = augmentar(X[i], y[i], rng)
        a.imshow(img); a.set_title(f"{y[i]:+.2f} -> {ang:+.2f}", fontsize=9); a.axis("off")
    fig2.suptitle("Grid 4x6 com augmentation (steering original -> apos augmentation)")
    fig2.tight_layout(); fig2.savefig(SAIDA / "grid_4x6_augmentation.png", dpi=110)

    np.savez(SAIDA / "split_indices.npz", treino=tr, validacao=va, teste=te, treino_balanceado=tr[sel])
    print("\nFiguras e indices salvos em:", SAIDA)
    plt.show()
