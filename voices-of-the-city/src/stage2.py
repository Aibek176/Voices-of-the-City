"""Stage 2: conditional VAE and conditional WGAN-GP on sentence embeddings."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.linalg import sqrtm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from torch import nn

from .common import FIG, SEEDS, prepare, save_json, seed_all

C, Z = 7, 32
EPOCHS_VAE, EPOCHS_GAN = 60, 120


def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2),
                         nn.Linear(h, o))


def onehot(y):
    return nn.functional.one_hot(y, C).float()


def train_vae(x, y, beta=1.0, seed=0):
    seed_all(seed)
    d = x.shape[1]
    enc, dec = mlp(d + C, 2 * Z), mlp(Z + C, d)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], 1e-3)
    for _ in range(EPOCHS_VAE):
        for i in torch.randperm(len(x)).split(128):
            mu, lv = enc(torch.cat([x[i], onehot(y[i])], 1)).chunk(2, 1)
            z = mu + torch.randn_like(mu) * (lv / 2).exp()
            # embeddings are unit vectors: scale targets to unit variance so beta=1 is meaningful
            rec = ((dec(torch.cat([z, onehot(y[i])], 1)) - x[i]) ** 2).sum(1).mean() * d / 2
            kl = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(1).mean()
            opt.zero_grad()
            (rec + beta * kl).backward()
            opt.step()
    return enc, dec


def train_gan(x, y, seed=0):
    seed_all(seed)
    d = x.shape[1]
    gen, crit = mlp(Z + C, d), mlp(d + C, 1)
    og = torch.optim.Adam(gen.parameters(), 2e-4, betas=(0.0, 0.9))
    oc = torch.optim.Adam(crit.parameters(), 2e-4, betas=(0.0, 0.9))
    step = 0
    for _ in range(EPOCHS_GAN):
        for i in torch.randperm(len(x)).split(128):
            real, c = x[i], onehot(y[i])
            fake = sample(gen, y[i])
            a = torch.rand(len(i), 1)
            mix = (a * real + (1 - a) * fake.detach()).requires_grad_(True)
            grad = torch.autograd.grad(crit(torch.cat([mix, c], 1)).sum(), mix, create_graph=True)[0]
            loss = (crit(torch.cat([fake.detach(), c], 1)).mean() - crit(torch.cat([real, c], 1)).mean()
                    + 10 * ((grad.norm(2, 1) - 1) ** 2).mean())
            oc.zero_grad()
            loss.backward()
            oc.step()
            step += 1
            if step % 5 == 0:
                g = -crit(torch.cat([sample(gen, y[i]), c], 1)).mean()
                og.zero_grad()
                g.backward()
                og.step()
    return gen


def sample(net, y):
    out = net(torch.cat([torch.randn(len(y), Z), onehot(y)], 1))
    return nn.functional.normalize(out, dim=1)


def frechet(a, b):
    """FID formula applied to sentence embeddings."""
    c1, c2 = np.cov(a.T), np.cov(b.T)
    cov = sqrtm(c1 @ c2).real
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(c1 + c2 - 2 * cov))


def evaluate(fake, yf, xtr, xte, yte, modes):
    """Quality, mode collapse, TSTR, privacy for one synthetic set."""
    real_share = np.bincount(modes.predict(xte), minlength=modes.n_clusters) / len(xte)
    share = np.bincount(modes.predict(fake), minlength=modes.n_clusters) / len(fake)
    clf = LogisticRegression(max_iter=2000, C=10).fit(fake, yf)
    nn_train = (fake @ xtr.T).argmax(1)
    d_tr = 1 - (fake @ xtr.T).max(1)
    d_te = 1 - (fake @ xte.T).max(1)
    # equal-sized reference sets make "closer to train" = 0.5 when there is no memorisation
    sub = np.random.default_rng(0).choice(len(xtr), len(xte), replace=False)
    d_sub = 1 - (fake @ xtr[sub].T).max(1)
    return {"frechet": frechet(fake, xte),
            "modes_covered": int((share >= 0.25 * real_share).sum()),
            "mode_tv_distance": float(0.5 * np.abs(share - real_share).sum()),
            "unique_nn_fraction": len(np.unique(nn_train)) / len(fake),
            "tstr_macro_f1": f1_score(yte, clf.predict(xte), average="macro"),
            "closer_to_train_share": float((d_sub < d_te).mean()),
            "min_nn_distance": float(d_tr.min()), "exact_copies": int((d_tr < 1e-4).sum())}


def summarise(rows):
    d = pd.DataFrame(rows)
    return {c: f"{d[c].mean():.3f} ± {d[c].std(ddof=0):.3f}" for c in d}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df, x, _ = prepare()
    codes, names = pd.factorize(df.topic, sort=True)
    tr, te = (df.split == "train").values, (df.split == "test").values
    xt, yt = torch.tensor(x[tr]), torch.tensor(codes[tr])
    xtr, xte, yte = x[tr], x[te], codes[te]
    modes = KMeans(20, n_init=4, random_state=0).fit(xtr)

    res = {"vae": [], "gan": []}
    models = {}
    for s in SEEDS:
        enc, dec = train_vae(xt, yt, 1.0, s)
        gen = train_gan(xt, yt, s)
        for name, net in (("vae", dec), ("gan", gen)):
            with torch.no_grad():
                fake = sample(net, yt).numpy()
            res[name].append(evaluate(fake, codes[tr], xtr, xte, yte, modes))
        if s == 0:
            models = {"enc": enc, "dec": dec, "gen": gen}
    real = LogisticRegression(max_iter=2000, C=10).fit(xtr, codes[tr])

    sweep = []
    for beta in (0.1, 0.5, 1.0, 2.0, 4.0):
        enc, dec = train_vae(xt, yt, beta)
        with torch.no_grad():
            mu, lv = enc(torch.cat([xt, onehot(yt)], 1)).chunk(2, 1)
            rec = dec(torch.cat([mu, onehot(yt)], 1))
            fake = sample(dec, yt).numpy()
        kl = -0.5 * (1 + lv - mu**2 - lv.exp())
        sweep.append({"beta": beta, "recon_mse": float(((rec - xt) ** 2).sum(1).mean()),
                      "kl": float(kl.sum(1).mean()), "active_dims": int((kl.mean(0) > 0.01).sum()),
                      "frechet": frechet(fake, xte)})

    enc, dec = models["enc"], models["dec"]
    with torch.no_grad():
        mu = enc(torch.cat([xt, onehot(yt)], 1))[:, :Z]
    p = PCA(2, random_state=0).fit_transform(mu.numpy())
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for a, col, title in zip(ax, [df.lang[tr], df.topic[tr]], ["language", "topic"]):
        a.scatter(*p.T, c=pd.factorize(col)[0], s=3, cmap="tab10")
        a.set_title(f"cVAE latent means (PCA) by {title}")
    plt.tight_layout()
    plt.savefig(FIG / "latent.png", dpi=150)
    plt.close()

    texts = df.text[tr].tolist()

    def nearest(vecs):
        return [texts[i] for i in (vecs @ xtr.T).argmax(1)]

    with torch.no_grad():
        i, j = 0, int(np.where((codes[tr] == codes[tr][0]) & (np.arange(len(xtr)) > 100))[0][0])
        a = torch.linspace(0, 1, 6)[:, None]
        z = (1 - a) * mu[i] + a * mu[j]
        path = nn.functional.normalize(dec(torch.cat([z, onehot(yt[[i] * 6])], 1)), dim=1).numpy()
        y5 = torch.arange(C)
        retrieval = {m: dict(zip(names[y5.numpy()], nearest(sample(models[k], y5).numpy())))
                     for m, k in (("vae", "dec"), ("gan", "gen"))}

    save_json("stage2", {
        "vae": summarise(res["vae"]), "gan": summarise(res["gan"]),
        "train_real_test_real_f1": f1_score(yte, real.predict(xte), average="macro"),
        "frechet_real_train_vs_test": frechet(xtr, xte), "beta_sweep": sweep,
        "interpolation": nearest(path), "retrieval": retrieval})


if __name__ == "__main__":
    main()
