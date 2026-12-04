"""Benchmark sonuçlarının grafikleri. benchmark.py tarafından çağrılır.

Her grafik bir soruyu cevaplar:
  01_adaylar             Hangi aday hangi ölçütte ne kadar iyi?
  02_bosluk_kapatma      Model zemin (en iyi rakip) ile tavan (insan) arasında nerede?
  03_sahne               Model hangi sahnede iyi, hangisinde zayıf?
  04_net_yakin           Model net ve yakın karelerde nasıl davranıyor?
  05_karisiklik          Model hangi yöntemi hangisiyle karıştırıyor?
  06_secim_dagilimi      Model yöntemleri gerçek kazananlarla aynı sıklıkta mı seçiyor?
  07_kayip_oy_dagilimi   Hatalar küçük mü büyük mü? (ortalama gizler, dağılım gösterir)
  08_yuzde_tahmini       Model oy yüzdelerini ne kadar iyi tahmin ediyor?
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INSAN = "İnsan tutarlılığı"
GRI, YESIL = "#9aa5b1", "#54a24b"
MODEL_RENK = ["#e45756", "#4c78a8", "#f58518", "#b279a2"]
OLCUT_AD = {"top1": "Top-1 isabet (%)", "memnuniyet": "Memnuniyet (%)",
            "kayip_oy": "Kayıp oy (puan, düşük iyi)", "yuzde_hatasi": "Yüzde hatası (puan, düşük iyi)"}


def _renkler(adaylar, modeller):
    r = {}
    for a in adaylar:
        r[a] = YESIL if a == INSAN else (MODEL_RENK[modeller.index(a) % 4] if a in modeller else GRI)
    return r


def _kaydet(fig, klasor, ad):
    fig.tight_layout()
    fig.savefig(klasor / f"{ad}.png", dpi=130)
    plt.close(fig)


def _ort(sonuc, olcut):
    o = sonuc.groupby("aday", sort=False)[olcut].mean()
    return o * 100 if olcut == "top1" else o


def adaylar_grafigi(sonuc, modeller, klasor):
    adaylar = list(dict.fromkeys(sonuc.aday))
    renk = _renkler(adaylar, modeller)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, olcut in zip(axes.ravel(), OLCUT_AD):
        o = _ort(sonuc, olcut).dropna()
        dusuk_iyi = olcut in ("kayip_oy", "yuzde_hatasi")
        o = o.sort_values(ascending=dusuk_iyi)
        ax.barh(o.index, o.values, color=[renk[a] for a in o.index])
        for i, v in enumerate(o.values):
            ax.text(v, i, f" {v:.1f}", va="center", fontsize=8)
        ax.invert_yaxis()
        ax.set_title(OLCUT_AD[olcut])
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Adayların karşılaştırması (gri: rakipler, renkli: modeller, yeşil: insan tavanı)")
    _kaydet(fig, klasor, "01_adaylar")


def bosluk_grafigi(bosluk, klasor):
    """Her model ve ölçüt için zemin → tavan çubuğu, model konumu işaretli."""
    b = bosluk[bosluk.grup == "tümü"]
    modeller = list(dict.fromkeys(b.model))
    olcutler = list(dict.fromkeys(b["ölçüt"]))
    fig, axes = plt.subplots(len(modeller), 1, figsize=(12, 0.8 + 0.75 * len(olcutler) * len(modeller)), squeeze=False)
    for ax, m, renk in zip(axes[:, 0], modeller, MODEL_RENK):
        bm = b[b.model == m].set_index("ölçüt").loc[olcutler]
        y = np.arange(len(olcutler))
        ax.barh(y, [100] * len(y), color="#eeeeee", edgecolor=GRI)
        oran = bm["kapatma_%"].clip(-20, 120).to_numpy()
        ax.barh(y, oran, color=renk, alpha=0.85)
        for i, (o, (_, r)) in enumerate(zip(oran, bm.iterrows())):
            if pd.notna(r["tavan"]):
                yazi = f"%{r['kapatma_%']:.0f}   (rakip {r['rakip']:.1f} → model {r['model_deger']:.1f} → tavan {r['tavan']:.1f})"
            else:
                yazi = f"%{r['kapatma_%']:.0f}   (rakip {r['rakip']:.1f} → model {r['model_deger']:.1f}; hata ne kadar azaldı)"
            ax.text(max(o, 0) + 1, i, yazi, va="center", fontsize=8)
        ax.set_yticks(y, [OLCUT_AD.get(o, o) if "hata" not in o else "Yüzde hatası: rakibe göre azalma\n(%100 = hatasız)" for o in olcutler])
        ax.set_xlim(-20, 160)
        ax.axvline(0, c=GRI, lw=1)
        ax.axvline(100, c=YESIL, lw=1.5, ls="--")
        ax.set_title(f"{m}: zemin (en iyi rakip, %0) ile tavan (insan, %100) arasında nerede?", fontsize=10)
        ax.invert_yaxis()
    _kaydet(fig, klasor, "02_bosluk_kapatma")


def sahne_grafigi(sonuc, modeller, klasor):
    if "sahne" not in sonuc or sonuc.sahne.isna().all():
        return
    sec = modeller + ["Hep en popüler", "Metriğe göre (entropi)", INSAN]
    renk = _renkler(sec, modeller)
    renk["Hep en popüler"], renk["Metriğe göre (entropi)"] = "#bab0ac", "#79706e"
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, olcut in zip(axes, ["top1", "memnuniyet"]):
        t = sonuc[sonuc.aday.isin(sec)].pivot_table(index="sahne", columns="aday", values=olcut)[sec]
        if olcut == "top1":
            t *= 100
        x = np.arange(len(t))
        w = 0.8 / len(sec)
        for i, a in enumerate(sec):
            ax.bar(x + i * w - 0.4 + w / 2, t[a], w, label=a, color=renk[a])
        ax.set_xticks(x, t.index)
        ax.set_title(f"Sahneye göre {OLCUT_AD[olcut]}")
        ax.grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _kaydet(fig, klasor, "03_sahne")


def net_yakin_grafigi(sonuc, modeller, klasor):
    sec = modeller + ["Hep en popüler", INSAN]
    renk = _renkler(sec, modeller)
    renk["Hep en popüler"] = "#bab0ac"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, olcut in zip(axes, ["top1", "kayip_oy"]):
        t = sonuc[sonuc.aday.isin(sec)].pivot_table(index="tur", columns="aday", values=olcut)[sec]
        if olcut == "top1":
            t *= 100
        x = np.arange(len(t))
        w = 0.8 / len(sec)
        for i, a in enumerate(sec):
            ax.bar(x + i * w - 0.4 + w / 2, t[a], w, label=a, color=renk[a])
        ax.set_xticks(x, [f"{i} kareler" for i in t.index])
        ax.set_title(OLCUT_AD[olcut])
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Net ve yakın kareler (yakın karelerde insan grupları küçük ve gürültülüdür; kayıp oy tavanı düşük tahmin edilir)",
                 fontsize=9)
    _kaydet(fig, klasor, "04_net_yakin")


def karisiklik_grafigi(sonuc, modeller, yontemler, klasor):
    fig, axes = plt.subplots(1, len(modeller), figsize=(6 * len(modeller), 5), squeeze=False)
    for ax, m in zip(axes[0], modeller):
        s = sonuc[sonuc.aday == m]
        t = pd.crosstab(s.kazanan, s.model_secimi).reindex(index=yontemler, columns=yontemler, fill_value=0)
        oran = t.div(t.sum(1).replace(0, 1), axis=0) * 100
        ax.imshow(oran, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(yontemler)):
            for j in range(len(yontemler)):
                ax.text(j, i, f"{t.iat[i, j]}\n%{oran.iat[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if oran.iat[i, j] > 55 else "black")
        ax.set_xticks(range(len(yontemler)), yontemler, rotation=30)
        ax.set_yticks(range(len(yontemler)), yontemler)
        ax.set_xlabel("Modelin seçimi")
        ax.set_ylabel("Gerçek kazanan")
        ax.set_title(m, fontsize=10)
    fig.suptitle("Karışıklık matrisi: köşegen = doğru; satırdaki % = o yöntemin kazandığı karelerde modelin seçim dağılımı")
    _kaydet(fig, klasor, "05_karisiklik")


def secim_dagilimi_grafigi(sonuc, modeller, yontemler, klasor):
    ilk = sonuc[sonuc.aday == modeller[0]]
    seriler = {"Gerçek kazanan": ilk.kazanan.value_counts()}
    for m in modeller:
        seriler[m] = sonuc[sonuc.aday == m].model_secimi.value_counts()
    t = pd.DataFrame(seriler).reindex(yontemler).fillna(0)
    t = t / t.sum() * 100
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(yontemler))
    w = 0.8 / t.shape[1]
    renk = [YESIL] + MODEL_RENK
    for i, c in enumerate(t.columns):
        ax.bar(x + i * w - 0.4 + w / 2, t[c], w, label=c, color=renk[i])
    ax.set_xticks(x, yontemler)
    ax.set_ylabel("Karelerin %'si")
    ax.set_title("Model yöntemleri gerçek kazananlarla aynı sıklıkta mı seçiyor? (az seçilen = model o yöntemi 'görmüyor')")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    _kaydet(fig, klasor, "06_secim_dagilimi")


def kayip_oy_grafigi(sonuc, modeller, klasor):
    sec = ["Rastgele", "Metriğe göre (entropi)", "Hep en popüler"] + modeller
    veri = [sonuc[sonuc.aday == a].kayip_oy.to_numpy() for a in sec]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    bp = ax.boxplot(veri, vert=False, patch_artist=True, showmeans=True)
    for p, a in zip(bp["boxes"], sec):
        p.set_facecolor(_renkler(sec, modeller)[a])
    ax.set_yticks(range(1, len(sec) + 1), sec)
    ax.set_xlabel("Kayıp oy (puan): kazananın yüzdesi − seçilen yöntemin yüzdesi")
    ax.set_title("Hataların dağılımı (kutu: ortadaki %50, üçgen: ortalama, 0: kazanan seçildi)", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    _kaydet(fig, klasor, "07_kayip_oy_dagilimi")


def yuzde_grafigi(sonuc, modeller, yontemler, klasor):
    fig, axes = plt.subplots(1, len(modeller), figsize=(6 * len(modeller), 5.5), squeeze=False)
    renk = plt.get_cmap("tab10")
    for ax, m in zip(axes[0], modeller):
        s = sonuc[sonuc.aday == m]
        for i, y in enumerate(yontemler):
            ax.scatter(s[f"gercek_%{y}"], s[f"tahmin_%{y}"], s=6, alpha=0.35, color=renk(i), label=y)
        ax.plot([0, 100], [0, 100], c="k", lw=1, ls="--")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Gerçek oy yüzdesi")
        ax.set_ylabel("Modelin tahmin ettiği yüzde")
        ax.set_title(f"{m}\nortalama yüzde hatası: {s.yuzde_hatasi.mean():.1f} puan", fontsize=10)
        ax.legend(fontsize=8, markerscale=3)
        ax.grid(alpha=0.3)
    fig.suptitle("Yüzde tahmini: noktalar kesikli çizgiye ne kadar yakınsa o kadar iyi. "
                 "Yatay bir bant = model yüzdeleri hep aynı tahmin ediyor (ayırt edemiyor)", fontsize=9)
    _kaydet(fig, klasor, "08_yuzde_tahmini")


def hepsini_ciz(sonuc, bosluk, modeller, yontemler, klasor: Path):
    klasor.mkdir(parents=True, exist_ok=True)
    adaylar_grafigi(sonuc, modeller, klasor)
    bosluk_grafigi(bosluk, klasor)
    sahne_grafigi(sonuc, modeller, klasor)
    net_yakin_grafigi(sonuc, modeller, klasor)
    karisiklik_grafigi(sonuc, modeller, yontemler, klasor)
    secim_dagilimi_grafigi(sonuc, modeller, yontemler, klasor)
    kayip_oy_grafigi(sonuc, modeller, klasor)
    yuzde_grafigi(sonuc, modeller, yontemler, klasor)
    return sorted(p.name for p in klasor.glob("*.png"))
