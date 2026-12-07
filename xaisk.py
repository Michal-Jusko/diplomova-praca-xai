"""xaisk – knižnica pre praktickú časť DP (XAI pre detekciu toxicity v SK).

Verzia 4 (30. 11. 2026) – spresnenia podľa písomného feedbacku školiteľa k 3. konzultácii
(prezentácia v3). Verzia 3 (10. 11. 2026) – úpravy podľa feedbacku ku konzultácii v 5. týždni.

Značky v komentároch – feedback ku konzultácii v 5. týždni (v3):
  [Bn] = n-tý bod časti „Hodnotenie a feedback“, [On] = odpoveď na n-tú otázku:
  [B2]  audit dát – userNNNN, duplicity, únik, takmer-duplicity train–test (iba meranie)
  [B3]  fixný split, mení sa iba seed tréningu
  [B4]  RQ1 až po 3 seedoch (priemer ± SD)               [B5]  rovnaký tuningový postup a rozpočet
  [B6]  test už nebol použitý iba raz -> rozhodnutia iba na validation, pilotné texty sa vylúčia
  [B7]  presná definícia top-k, sleduje sa p(pôvodne vysvetľovanej triedy)
  [B8]  stabilita rozdelená: opakovateľnosť / citlivosť na nastavenie / robustnosť voči vstupu
  [B9-10] IG baseline: jedna vopred odôvodnená (<mask>) pre oba modely, NEvyberá sa podľa p ≈ 0,5
  [B11] rovnaké perturbácie pre všetko, flip rate zvlášť, robustnosť iba pri nezmenenej triede
  [B12] userNNNN ako možný shortcut (asociácia, kontrafaktuál, XAI)   [B13] TF-IDF vynechaný
  [O3]  stabilita na 200 vopred vybraných stratifikovaných textoch, rovnakých pre všetko

Značky – feedback k 3. konzultácii (v4):
  [P1]  RQ1: záver = konzistentnosť smeru cez seedy + súhrnná veľkosť rozdielu (pooled bootstrap);
        NEpožaduje sa CI bez nuly v každom seede; z 3 seedov žiadna inferencia o variabilite tréningu
  [P2]  opakovateľnosť: IG NIE je medzi porovnávanými metódami (deterministický algoritmus)
  [P3]  cross-seed: primárne iba texty, kde seedy 42/43/44 predikujú TÚ ISTÚ triedu
  [P4]  RQ3 = konzistentnosť zistení naprieč modelmi a dvoma aplikačnými nastaveniami; žiadny
        inferenčný test „ToxicSK vs. hate_speech_slovak“ (iné texty, anotácia, distribúcia tried)
  [P5]  userNNNN, krok B: navyše štandardizácia všetkých zmienok na jeden token `user`
  [Q1]  <mask> = hlavná baseline, ale NIE „neutrálna“ – výstup all-mask sa kontroluje na validation
  [Q2]  ladí sa iba lr; rovnaký efektívny batch size pre oba modely (gradient accumulation)
  [Q3]  pilot v2: rozpočet LIME/SHAP podľa pravidla klesajúcich prínosov (technické stopping
        rule, nie prah kvality); IG n_steps: ≥ 95 % textov v tolerancii completeness + kontrola zvyšku
  [Q4]  pilotné testovacie texty (39 textov ToxicSK, každý model mal v pilote inú vzorku 20 textov) = vývojová diagnostická množina, z finálneho XAI vyradené;
        NEtvrdiť „test použitý iba raz“ / „úplne blind test“
  [T1]–[T9] úlohy do 4. konzultácie (zmrazenie na validation, RQ1 komplet, XAI, cross-seed,
        userNNNN, podklady k RQ1–RQ3, tabuľky a grafy generované priamo z výstupov)

Prehľad:
  dáta a split            -> audit_dataset(), make_split(), near_duplicates()
  klasifikácia (RQ1)      -> tune_learning_rate(), train_and_evaluate(), majority_baseline(),
                             compare_classifiers(), aggregate_seeds()
  reprodukovateľnosť      -> set_seed(), save_run_manifest()
  XAI                     -> explain_lime / explain_shap / explain_ig, ig_baseline_diagnostics()
  metriky XAI (RQ2, RQ3)  -> faithfulness_metrics (vymazanie aj <mask>), naopc_bounds/naopc,
                             agreement_vs_reference (opakovateľnosť, citlivosť), robustness_pair,
                             compactness_metrics, method_agreement
  pilot v2 (Q1, Q3)       -> budget_pilot()/select_budget(), ig_steps_pilot()/select_ig_steps(),
                             ig_baseline_check(), xai_overrides_from_pilot()
  beh                     -> select_shared_ids(), run_xai() (pokračuje po odpojení), summarize_xai()
  RQ1 (P1)                -> compare_classifiers() pre seed, pooled_seed_bootstrap_f1_diff(), rq1_summary()
  RQ3 (P3, P4)            -> compare_models_xai(), compare_models_robustness(), compare_models_cross_seed(),
                             rq3_consistency()
  userNNNN (B12, P5)      -> user_token_association(), user_token_counterfactual(), user_token_effects(),
                             user_token_tokenization(), user_token_xai(), user_token_validation()
  kvalitatívna analýza    -> failure_cases() – podklady pre doplnkovú RQ4 (irónia, implicitná toxicita)
  tabuľky a grafy (T9)    -> export_tables(), fig_rq1_seeds(), fig_methods_by_model()

Opravy po pilote (v2, ponechané): (1) jedna perturbácia na text a typ, spoločná pre všetky metódy
aj modely, (2) L2 zmena nad normalizovanými vysvetleniami, (4) faithfulness aj s náhradou <mask>
+ NAOPC, (5) spoločné texty pre oba modely, (6) faithfulness na celom spôsobilom teste, stabilita
a robustnosť na stratifikovanej podmnožine, (7) neviditeľné znaky nie sú jednotkou vysvetlenia.
Oprava (3) z v2 (výber IG baseline podľa p ≈ 0,5 zvlášť pre každý model) je vo v3 ZRUŠENÁ [B9-10].

Všetky tri XAI metódy pracujú nad TOU ISTOU jednotkou vysvetlenia (slovo / interpunkcia / emoji
zo spoločného segmentera) a vysvetľujú pravdepodobnosť predikovanej triedy c* = argmax p(c|x)
pôvodného textu. Odstránenie jednotky = jej vymazanie z textu (render_units); rovnaký mechanizmus
používajú LIME, SHAP aj metriky faithfulness, takže porovnanie je férové.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import re
import time
import unicodedata
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------
# 0. Konfigurácia a reprodukovateľnosť (úloha 5)
# ----------------------------------------------------------------------------------------------

MODELS = {
    "slovakbert": {"hf_id": "gerulata/slovakbert", "note": "RoBERTa-base, jazykovo špecifický (SK)"},
    "xlmr": {"hf_id": "FacebookAI/xlm-roberta-base", "note": "XLM-RoBERTa-base, viacjazyčný (100 jazykov)"},
}

DATASETS = {
    "toxicsk": {"hf_id": "TUKE-KEMT/toxic-sk", "label_names": {0: "non-toxic", 1: "toxic"}},
    "hss": {"hf_id": "TUKE-KEMT/hate_speech_slovak",
            "label_names": {0: "not-hateful-or-offensive", 1: "hateful-or-offensive"}},
}


@dataclass
class Config:
    dataset: str = "toxicsk"
    dataset_revision: str = "main"          # po prvom behu nahradiť commit SHA z manifestu
    model: str = "slovakbert"
    model_revision: str = "main"
    output_root: str = "outputs"
    # split
    split_seed: int = 42
    val_fraction: float = 0.10              # z oficiálneho train, stratifikovane, po skupinách textu
    # tréning
    # [B3, B4] split je fixný (split_seed); pri opakovaných behoch sa mení IBA seed tréningu
    # (inicializácia klasifikačnej hlavy + poradie dát; Dodge et al., 2020).
    seeds: List[int] = field(default_factory=lambda: [42, 43, 44])
    max_length: int = 128                   # potvrdiť z auditu (p95–p99 dĺžky v tokenoch)
    learning_rate: float = 2e-5             # prepíše sa hodnotou z tune_learning_rate()
    # [B5] Rovnaký tuningový postup a rozpočet pre oba modely: rovnaká mriežka learning rate,
    # rovnaký max. počet epôch a early stopping, výber podľa validation macro-F1, tuningový seed 42.
    # Mriežka {1e-5, 2e-5, 3e-5} je štandardná pri dolaďovaní RoBERTa modelov (Liu et al., 2019,
    # tab. 10 – GLUE). Optimálne lr sa môže medzi modelmi líšiť – to je zámer, nie chyba.
    lr_grid: Tuple[float, ...] = (1e-5, 2e-5, 3e-5)
    tune_seed: int = 42
    # [Q2] Batch size sa NEladí. Pevný EFEKTÍVNY batch size je rovnaký pre oba modely; batch_size je
    # veľkosť jednej dávky na GPU. Ak sa XLM-R (väčší slovník -> viac pamäte) nezmestí, zníži sa
    # batch_size (napr. 8) a rozdiel dorovná gradient accumulation (16 = 8 × 2) – efektívny batch,
    # počet krokov optimalizátora aj rozvrh lr zostanú rovnaké.
    effective_batch_size: int = 16
    batch_size: int = 16
    max_epochs: int = 5
    warmup_ratio: float = 0.10
    weight_decay: float = 0.01
    early_stopping_patience: int = 2
    fp16: bool = True
    # XAI
    xai_n_faith: Optional[int] = None       # None = všetky spôsobilé testovacie texty
    xai_n_stab: int = 200                   # [O3] podmnožina pre stabilitu, robustnosť a cross-seed
    xai_min_units: int = 3
    xai_max_units: int = 60
    xai_seed: int = 42
    # [B9-10] Hlavná IG baseline je VOPRED zvolená a rovnaká pre oba modely: obsahové tokeny sa
    # nahradia tokenom <mask>, špeciálne tokeny <s>, </s> ostanú. Odôvodnenie: <mask> je jediný
    # token, ktorý sa model pri MLM predtrénovaní naučil interpretovať ako „tu chýba informácia“
    # (Enguehard, 2023 – Sequential IG, Findings of ACL; tam <mask> zlepšil IG oproti <pad>),
    # kým <pad> a nulový vektor sú pre model netrénované vstupy mimo distribúcie. Oba modely sú
    # RoBERTa-typu a <mask> majú; zároveň sa zachová dĺžka sekvencie. f(baseline) sa iba REPORTUJE
    # (diagnostika), nie je kritériom výberu.
    # [Q1] <mask> NIE JE „neutrálna baseline“: aj vstup zložený len z <mask> môže dať nenulovú až
    # extrémnu predikciu. Preto sa jeho výstup kontroluje na validation (ig_baseline_diagnostics,
    # ig_steps_pilot) a zero/pad zostávajú ako analýza citlivosti. Po zmrazení sa baseline nemení.
    ig_baseline: str = "mask"
    # [B8, B9] ďalšie baseline iba ako citlivosť IG na nastavenie (nie „stabilita“, nie výber)
    ig_baseline_sensitivity: Tuple[str, ...] = ("zero", "pad")
    ig_baseline_diag_candidates: Tuple[str, ...] = ("zero", "pad", "unk", "mask", "mean")
    ig_baseline_n_val: int = 300
    ig_steps_check: int = 300               # citlivosť IG: n_steps 50 (s eskaláciou) vs. pevne 300
    naopc_beam: int = 5                     # Edin et al. (2025): B = 5 stačilo pre väčšinu datasetov
    naopc_max_units: int = 40               # nad tento počet jednotiek sa NAOPC nepočíta (čas)
    perturbations: Tuple[str, ...] = ("diacritics", "typo", "case")
    lime_num_samples: int = 500             # pozn.: knižnica lime má default 5000 -> citlivosť ×2, ×4
    lime_kernel_width: float = 25.0
    shap_max_evals: int = 500
    ig_n_steps: int = 50
    ig_steps_escalation: Tuple[int, ...] = (150, 300)
    ig_completeness_tol: float = 0.05       # absolútna tolerancia v jednotkách pravdepodobnosti p(c*)
    # [B8] opakovateľnosť = rovnaký vstup, rovnaké nastavenie, iný náhodný seed vysvetľovača
    repeat_lime: int = 5                    # LIME je stochastický (náhodné vzorkovanie okolia)
    repeat_shap: int = 5                    # SHAP Partition NIE JE úplne deterministický: vo fronte priorít
                                            # rieši zhody cez np.random.randn() (shap/explainers/_partition.py),
                                            # takže pri obmedzenom max_evals môže rozvinúť iné uzly hierarchie
    # [P2, T5] IG sa v opakovateľnosti NEPOROVNÁVA a ani sa „nedokazuje“: pri rovnakom modeli, vstupe,
    # baseline a n_steps je deterministický – zhoda 1 by bola vlastnosť algoritmu, nie „lepšia
    # opakovateľnosť“. Pri IG sa skúma citlivosť na baseline a n_steps (sensitivity).
    repeat_methods: Tuple[str, ...] = ("lime", "shap")
    # [B8] citlivosť na nastavenie = násobky výpočtového rozpočtu (LIME num_samples, SHAP max_evals)
    sens_budget_factors: Tuple[int, ...] = (2, 4)
    # [Q3] pilot v2 – výber rozpočtu LIME/SHAP pravidlom klesajúcich prínosov (technické stopping
    # rule stanovené VOPRED, nie prah kvality vysvetlenia): kandidáti = základ × budget_grid_factors,
    # referencia = základ × budget_ref_factor; vyberie sa najnižší kandidát, pri ktorom ďalšie
    # zvýšenie rozpočtu zlepší medián Spearmanovho ρ s referenciou o menej ako budget_min_gain.
    budget_grid_factors: Tuple[int, ...] = (1, 2, 4)
    budget_ref_factor: int = 8
    budget_min_gain: float = 0.02
    # [Q3] pilot v2 – IG: najmenší n_steps z mriežky, pri ktorom aspoň ig_min_ok_share textov spĺňa
    # |Σ atribúcií − (f(x) − f(x'))| ≤ ig_completeness_tol (bez eskalácie); zvyšok sa kontroluje.
    ig_steps_grid: Tuple[int, ...] = (50, 100, 200, 300)
    ig_min_ok_share: float = 0.95
    random_baseline_perms: int = 10
    # [B7] top-k pre faithfulness: k = ceil(p · d) jednotiek, p ∈ k_fracs (ERASER, DeYoung et al., 2020)
    k_fracs: Tuple[float, ...] = (0.01, 0.05, 0.10, 0.20, 0.50)
    # [B7] top-k pre zhodu vysvetlení (stabilita, robustnosť, cross-seed, zhoda metód): k = ceil(0.2 · d)
    agree_k_frac: float = 0.20

    def run_dir(self, seed: Optional[int] = None) -> str:
        s = f"seed{seed}" if seed is not None else ""
        return os.path.join(self.output_root, "runs", self.dataset, self.model, s)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def environment_info() -> Dict[str, str]:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ["torch", "transformers", "datasets", "shap", "lime", "captum", "sklearn", "numpy", "pandas", "scipy"]:
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "?")
        except Exception:
            info[pkg] = "not installed"
    try:
        import torch
        info["cuda"] = str(torch.version.cuda)
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except Exception:
        pass
    return info


def df_fingerprint(df: pd.DataFrame, cols: Sequence[str] = ("id", "text", "label")) -> str:
    h = hashlib.sha256()
    for row in df[list(cols)].astype(str).itertuples(index=False):
        h.update("\x1f".join(row).encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()[:16]


def save_run_manifest(path: str, cfg: Config, extra: Optional[dict] = None) -> dict:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    manifest = {"config": asdict(cfg), "environment": environment_info(),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if extra:
        manifest.update(extra)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2, default=str)
    return manifest


# ----------------------------------------------------------------------------------------------
# 1. Načítanie a audit datasetu (úloha 2)
# ----------------------------------------------------------------------------------------------

def load_hf_dataset(name: str, revision: str = "main") -> Tuple[pd.DataFrame, dict]:
    """Načíta oficiálny train/test split z Hugging Face. Vracia DataFrame so stĺpcom orig_split."""
    from datasets import load_dataset
    spec = DATASETS[name]
    ds = load_dataset(spec["hf_id"], revision=revision)
    frames = []
    for split in ds.keys():
        d = ds[split].to_pandas()
        d["orig_split"] = split
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    missing = {"text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"Dataset {name}: chýbajú stĺpce {missing}")
    if "id" not in df.columns:
        df["id"] = np.arange(len(df))
    meta = {"hf_id": spec["hf_id"], "requested_revision": revision}
    try:  # skutočný commit SHA kvôli reprodukovateľnosti
        from huggingface_hub import HfApi
        meta["resolved_sha"] = HfApi().dataset_info(spec["hf_id"], revision=revision).sha
    except Exception as e:  # pragma: no cover
        meta["resolved_sha"] = f"unknown ({type(e).__name__})"
    return df[["id", "text", "label", "orig_split"]], meta


def norm_key(text: str) -> str:
    """Kľúč na hľadanie duplicít (nikdy sa nepodáva modelu): NFC, casefold, zlúčené medzery.
    Diakritika sa zachováva – v SK rozlišuje slová."""
    t = unicodedata.normalize("NFC", str(text)).casefold()
    return re.sub(r"\s+", " ", t).strip()


# Jednotka = slovo | jeden znak interpunkcie/emoji. Neviditeľné formátovacie znaky (zero-width space,
# ZWNJ, ZWJ, LRM/RLM, word joiner, BOM) a variation selectors nie sú jednotkou – pri renderovaní
# textu z jednotiek sa vynechajú (oprava po pilote: ZWJ bol samostatné „slovo“).
INVISIBLE = "​-‏⁠﻿︀-️"
UNIT_RE = re.compile(rf"\w+(?:[-'’]\w+)*|[^\w\s{INVISIBLE}]", re.UNICODE)
USER_RE = re.compile(r"\buser\d+\b", re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF☀-➿]")


def audit_dataset(df: pd.DataFrame, tokenizers: Optional[Dict[str, object]] = None,
                  max_length: int = 128) -> Dict[str, pd.DataFrame]:
    """Kompletný audit pre úlohu 2. Vracia tabuľky (DataFrame), ktoré sa dajú priamo vložiť do DP."""
    out: Dict[str, pd.DataFrame] = {}
    d = df.copy()
    d["text"] = d["text"].astype(str)
    d["key"] = d["text"].map(norm_key)
    d["n_chars"] = d["text"].str.len()
    d["n_units"] = d["text"].map(lambda t: len(UNIT_RE.findall(t)))
    d["n_words"] = d["text"].map(lambda t: len(re.findall(r"\w+", t)))

    # 1) veľkosť a triedy
    cls = d.groupby(["orig_split", "label"]).size().unstack(fill_value=0)
    cls["spolu"] = cls.sum(axis=1)
    for c in [c for c in cls.columns if c != "spolu"]:
        cls[f"podiel_{c}"] = (cls[c] / cls["spolu"]).round(4)
    tot = d.groupby("label").size()
    cls.loc["SPOLU"] = list(tot.values) + [tot.sum()] + list((tot / tot.sum()).round(4).values)
    out["triedy"] = cls

    # 2) kvalita dát
    empty = d["text"].str.strip().eq("")
    dup_exact = d.duplicated("text", keep=False)
    dup_norm = d.duplicated("key", keep=False)
    conflict_keys = d.groupby("key")["label"].nunique()
    conflict_keys = set(conflict_keys[conflict_keys > 1].index)
    train_keys = set(d.loc[d.orig_split == "train", "key"])
    test_keys = set(d.loc[d.orig_split == "test", "key"])
    q = {
        "riadkov": len(d),
        "chýbajúci text (NaN)": int(df["text"].isna().sum()),
        "chýbajúci label (NaN)": int(df["label"].isna().sum()),
        "prázdne texty": int(empty.sum()),
        "duplicitné id": int(d["id"].duplicated().sum()),
        "riadky v exaktných duplicitách": int(dup_exact.sum()),
        "riadky v duplicitách po normalizácii": int(dup_norm.sum()),
        "unikátne texty s konfliktným labelom": len(conflict_keys),
        "texty prítomné v train aj test (únik)": len(train_keys & test_keys),
        "texty so zmienkou userNNNN": int(d["text"].str.contains(USER_RE).sum()),
        "texty s URL": int(d["text"].str.contains(URL_RE).sum()),
        "texty s emoji": int(d["text"].str.contains(EMOJI_RE).sum()),
    }
    out["kvalita"] = pd.DataFrame({"hodnota": q})
    out["konfliktne_duplicity"] = d[d["key"].isin(conflict_keys)].sort_values("key")[
        ["id", "orig_split", "label", "text"]]

    # 3) dĺžky
    pct = [0.5, 0.9, 0.95, 0.99]
    rows = []
    for (sp, lab), g in d.groupby(["orig_split", "label"]):
        for col in ["n_chars", "n_words", "n_units"]:
            s = g[col]
            rows.append({"split": sp, "label": lab, "miera": col, "mean": s.mean(), "min": s.min(),
                         **{f"p{int(p*100)}": s.quantile(p) for p in pct}, "max": s.max()})
    if tokenizers:
        for name, tok in tokenizers.items():
            lens = [len(x) for x in tok(d["text"].tolist(), add_special_tokens=True,
                                        truncation=False)["input_ids"]]
            d[f"tok_{name}"] = lens
            for (sp, lab), g in d.groupby(["orig_split", "label"]):
                s = g[f"tok_{name}"]
                rows.append({"split": sp, "label": lab, "miera": f"tokeny_{name}", "mean": s.mean(),
                             "min": s.min(), **{f"p{int(p*100)}": s.quantile(p) for p in pct},
                             "max": s.max()})
            # fertility = počet subword tokenov na slovo (dôležité pre SK vs. multilingválny model)
            fert = (d[f"tok_{name}"] - 2) / d["n_words"].clip(lower=1)
            q[f"fertility_{name} (tokeny/slovo, medián)"] = round(float(fert.median()), 3)
            q[f"orezané texty pri max_length={max_length} ({name})"] = int((d[f"tok_{name}"] > max_length).sum())
        out["kvalita"] = pd.DataFrame({"hodnota": q})
    out["dlzky"] = pd.DataFrame(rows).round(2)
    out["_rows"] = d  # pre grafy
    return out


# ----------------------------------------------------------------------------------------------
# 2. Rozdelenie dát (úloha 3)
# ----------------------------------------------------------------------------------------------

def make_split(df: pd.DataFrame, val_fraction: float = 0.10, seed: int = 42,
               conflicting: str = "drop_all") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Protokol:
    1. oficiálny test sa NIKDY nemení; žiadne rozhodnutie o metodike sa nerobí podľa neho
       ([Q4]: pozor, nepísať „test použitý iba raz“ – v pilote v1 sa naň už pozrelo),
    2. prázdne texty a konfliktné duplicity (rovnaký text, iný label) sa odstránia z train (report),
    3. texty z train, ktoré sa (po normalizácii) nachádzajú v teste, sa z train odstránia (únik),
    4. exaktné duplicity v train: ponechá sa prvý výskyt,
    5. validation = val_fraction z train, stratifikovane podľa labelu a PO SKUPINÁCH rovnakého
       normalizovaného textu (žiadny text nie je naraz v train aj validation).
    Vracia (split_df so stĺpcom split, report_df)."""
    from sklearn.model_selection import StratifiedGroupKFold
    d = df.copy()
    d["text"] = d["text"].astype(str)
    d["key"] = d["text"].map(norm_key)
    report = []
    test = d[d.orig_split == "test"].copy()
    train = d[d.orig_split != "test"].copy()
    report.append(("train pôvodne", len(train)))
    report.append(("test pôvodne (nemení sa)", len(test)))

    n = len(train); train = train[train.text.str.strip() != ""]
    report.append(("train: odstránené prázdne", n - len(train)))

    conf = train.groupby("key")["label"].nunique()
    conf = set(conf[conf > 1].index)
    if conflicting == "drop_all":
        n = len(train); train = train[~train.key.isin(conf)]
        report.append(("train: odstránené konfliktné duplicity (riadky)", n - len(train)))
    test_conf = test.groupby("key")["label"].nunique()
    report.append(("test: konfliktné duplicity (iba reportované)", int((test_conf > 1).sum())))

    n = len(train); train = train[~train.key.isin(set(test.key))]
    report.append(("train: odstránené kvôli úniku do testu", n - len(train)))

    n = len(train); train = train.drop_duplicates("key", keep="first")
    report.append(("train: odstránené duplicity (keep first)", n - len(train)))

    n_splits = max(2, int(round(1 / val_fraction)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, val_idx = next(sgkf.split(train, train["label"], groups=train["key"]))
    train["split"] = "train"
    train.iloc[val_idx, train.columns.get_loc("split")] = "validation"
    test["split"] = "test"
    out = pd.concat([train, test], ignore_index=True)
    assert not (set(out.loc[out.split == "train", "key"]) & set(out.loc[out.split == "validation", "key"]))
    assert not (set(out.loc[out.split != "test", "key"]) & set(out.loc[out.split == "test", "key"]))
    for sp in ["train", "validation", "test"]:
        g = out[out.split == sp]
        report.append((f"{sp}: výsledná veľkosť", len(g)))
        report.append((f"{sp}: podiel triedy 1", round(float(g.label.mean()), 4)))
    report.append(("split hash", df_fingerprint(out, ("id", "split"))))
    return out.drop(columns=["key"]), pd.DataFrame(report, columns=["krok", "hodnota"])


# ----------------------------------------------------------------------------------------------
# 3. Tréning a vyhodnotenie (úloha 4)
# ----------------------------------------------------------------------------------------------

def expected_calibration_error(y_true, proba1, n_bins: int = 10) -> float:
    """ECE (Guo et al., 2017) pre binárnu úlohu: dôvera = max(p0, p1), rovnomerné biny podľa dôvery.
    ECE = Σ_b (|B_b| / N) · |acc(B_b) − conf(B_b)|. Doplnok k RQ1 – kalibrácia ovplyvňuje aj XAI,
    lebo LIME/SHAP/IG vysvetľujú pravdepodobnosť, nie iba predikovanú triedu."""
    y_true = np.asarray(y_true); p1 = np.asarray(proba1, float)
    pred = (p1 >= 0.5).astype(int); conf = np.where(pred == 1, p1, 1 - p1)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y_true[m]).mean() - conf[m].mean())
    return float(ece)


def classification_report_df(y_true, y_pred, proba1=None, label_names=None) -> Tuple[pd.DataFrame, dict]:
    """Metriky RQ1. Hlavná metrika je macro-F1 (triedy sú nevyvážené, najmä v hate_speech_slovak);
    doplnkovo accuracy, F1 každej triedy [T2], ROC-AUC, PR-AUC (average precision pre triedu 1) a ECE."""
    from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                                 precision_recall_fscore_support, roc_auc_score)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    names = label_names or {0: "0", 1: "1"}
    per = pd.DataFrame({"trieda": [names[0], names[1]], "precision": p, "recall": r, "f1": f, "support": s})
    summary = {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": float(np.mean(p)), "macro_recall": float(np.mean(r)),
        "f1_class0": float(f[0]), "f1_class1": float(f[1]),          # [T2] per-class F1
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if proba1 is not None and len(set(y_true)) == 2:
        summary["roc_auc"] = roc_auc_score(y_true, proba1)
        summary["pr_auc"] = average_precision_score(y_true, proba1)
        summary["ece"] = expected_calibration_error(y_true, proba1)
    return per, summary


def bootstrap_ci(y_true, y_pred, metric: Callable, n: int = 1000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        vals.append(metric(y_true[idx], y_pred[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def resolve_model_sha(hf_id: str, revision: str = "main") -> str:
    """Commit SHA základného modelu na HF (reprodukovateľnosť – pripnutie revízie)."""
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(hf_id, revision=revision).sha
    except Exception as e:  # pragma: no cover
        return f"unknown ({type(e).__name__})"


def _encode_split(tok, split_df: pd.DataFrame, part: str, max_length: int):
    g = split_df[split_df.split == part]
    e = tok(g.text.tolist(), truncation=True, max_length=max_length)
    items = [{"input_ids": e["input_ids"][i], "attention_mask": e["attention_mask"][i],
              "labels": int(l)} for i, l in enumerate(g.label.tolist())]
    return items, g


def _collate(tok):
    import torch

    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id
        ids = torch.tensor([b["input_ids"] + [pad] * (m - len(b["input_ids"])) for b in batch])
        att = torch.tensor([b["attention_mask"] + [0] * (m - len(b["attention_mask"])) for b in batch])
        return ids, att, torch.tensor([b["labels"] for b in batch])
    return collate


def _predict_proba(mdl, dl, device, use_amp) -> np.ndarray:
    import torch
    mdl.eval(); P = []
    with torch.no_grad():
        for ids, att, _ in dl:
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = mdl(input_ids=ids.to(device), attention_mask=att.to(device)).logits
            P.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(P)


def train_model(cfg: Config, split_df: pd.DataFrame, seed: int, ckpt_dir: str, learning_rate: Optional[float] = None,
                model_name_or_path: Optional[str] = None, tokenizer=None, model=None, log: Callable = print) -> dict:
    """Iba tréning (AdamW + lineárny warmup, early stopping na validation macro-F1). Test sa tu
    NEPOUŽÍVA – funkciu volá aj ladenie hyperparametrov [B5, B6]. Najlepší checkpoint sa uloží do
    ckpt_dir. Vracia históriu, najlepšiu epochu a najlepšie validation macro-F1."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    from sklearn.metrics import f1_score

    lr = learning_rate if learning_rate is not None else cfg.learning_rate
    set_seed(seed)   # seed tréningu: inicializácia hlavy + poradie dávok; split sa NEMENÍ [B3]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = model_name_or_path or MODELS[cfg.model]["hf_id"]
    tok = tokenizer or AutoTokenizer.from_pretrained(path, revision=cfg.model_revision)
    mdl = model or AutoModelForSequenceClassification.from_pretrained(path, num_labels=2, revision=cfg.model_revision)
    mdl.to(device)
    os.makedirs(ckpt_dir, exist_ok=True)

    # [Q2] efektívny batch = batch_size × accum, rovnaký pre oba modely
    if cfg.effective_batch_size % cfg.batch_size:
        raise ValueError(f"effective_batch_size {cfg.effective_batch_size} nie je násobkom batch_size {cfg.batch_size}")
    accum = cfg.effective_batch_size // cfg.batch_size

    collate = _collate(tok)
    tr, _ = _encode_split(tok, split_df, "train", cfg.max_length)
    va, va_df = _encode_split(tok, split_df, "validation", cfg.max_length)
    gen = torch.Generator(); gen.manual_seed(seed)
    tr_dl = DataLoader(tr, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate, generator=gen)
    va_dl = DataLoader(va, batch_size=64, collate_fn=collate)

    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    params = [{"params": [p for n, p in mdl.named_parameters() if not any(nd in n for nd in no_decay)],
               "weight_decay": cfg.weight_decay},
              {"params": [p for n, p in mdl.named_parameters() if any(nd in n for nd in no_decay)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=lr)
    n_batches = len(tr_dl)
    steps_per_epoch = math.ceil(n_batches / accum)       # kroky optimalizátora (nie dávky)
    total = steps_per_epoch * cfg.max_epochs
    sch = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * total), total)
    use_amp = cfg.fp16 and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, best_epoch, bad, history = -1.0, -1, 0, []
    for epoch in range(cfg.max_epochs):
        mdl.train(); t0 = time.time(); losses = []
        opt.zero_grad()
        for bi, (ids, att, lab) in enumerate(tr_dl):
            # posledná skupina dávok v epoche môže mať menej ako accum dávok -> delí sa skutočným počtom
            group = min(accum, n_batches - (bi // accum) * accum)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = mdl(input_ids=ids.to(device), attention_mask=att.to(device), labels=lab.to(device)).loss
            scaler.scale(loss / group).backward()
            losses.append(loss.item())
            if (bi + 1) % accum == 0 or bi + 1 == n_batches:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sch.step()
                opt.zero_grad()
        pv = _predict_proba(mdl, va_dl, device, use_amp)
        vf1 = f1_score(va_df.label, pv.argmax(1), average="macro")
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_macro_f1": vf1,
                        "sec": round(time.time() - t0, 1)})
        log(f"[{cfg.dataset}/{cfg.model}/seed{seed}/lr{lr:g}] epoch {epoch+1}: loss={np.mean(losses):.4f} val_macroF1={vf1:.4f}")
        if vf1 > best:
            best, best_epoch, bad = vf1, epoch + 1, 0
            mdl.save_pretrained(ckpt_dir); tok.save_pretrained(ckpt_dir)
        else:
            bad += 1
            if bad >= cfg.early_stopping_patience:
                log("early stopping"); break
    return {"history": pd.DataFrame(history), "best_epoch": best_epoch, "best_val_macro_f1": best,
            "learning_rate": lr, "ckpt_dir": ckpt_dir, "base_model": path,
            "effective_batch_size": cfg.effective_batch_size, "grad_accum_steps": accum}


def evaluate_checkpoint(cfg: Config, split_df: pd.DataFrame, ckpt_dir: str, part: str = "test") -> Tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Predikcie a metriky checkpointu na danej časti splitu. part='test' sa vo finálnom behu volá
    raz pre každý natrénovaný seed, až po ukončení tréningu a bez spätnej väzby do nastavení [B6, Q4]."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = cfg.fp16 and device == "cuda"
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    mdl = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    items, g = _encode_split(tok, split_df, part, cfg.max_length)
    pt = _predict_proba(mdl, DataLoader(items, batch_size=64, collate_fn=_collate(tok)), device, use_amp)
    yhat = pt.argmax(1)
    per, summ = classification_report_df(g.label.values, yhat, pt[:, 1], DATASETS.get(cfg.dataset, {}).get("label_names"))
    preds = g[["id", "text", "label"]].copy()
    preds["p0"], preds["p1"], preds["pred"] = pt[:, 0], pt[:, 1], yhat
    preds["outcome"] = np.select([(preds.label == 1) & (preds.pred == 1), (preds.label == 0) & (preds.pred == 0),
                                  (preds.label == 0) & (preds.pred == 1)], ["TP", "TN", "FP"], "FN")
    del mdl
    return per, summ, preds


def train_and_evaluate(cfg: Config, split_df: pd.DataFrame, seed: int, model_name_or_path: Optional[str] = None,
                       tokenizer=None, model=None, log: Callable = print, learning_rate: Optional[float] = None,
                       tuning: Optional[dict] = None, existing_ckpt: Optional[str] = None) -> dict:
    """Finálny beh pre jeden seed: tréning (alebo prevzatie už natrénovaného checkpointu z ladenia,
    existing_ckpt – ten istý seed aj lr, netreba trénovať znova) + jedno vyhodnotenie testu pre seed.
    Do manifestu sa zapíše lr, výsledok ladenia, SHA základného modelu a hash splitu."""
    from sklearn.metrics import f1_score
    run_dir = cfg.run_dir(seed)
    os.makedirs(run_dir, exist_ok=True)
    best_path = os.path.join(run_dir, "best_model")
    lr = learning_rate if learning_rate is not None else cfg.learning_rate
    if existing_ckpt:
        import shutil
        if os.path.abspath(existing_ckpt) != os.path.abspath(best_path):
            shutil.copytree(existing_ckpt, best_path, dirs_exist_ok=True)
        tr = dict(tuning.get("train_info", {})) if tuning else {}
        history = pd.DataFrame(tr.get("history", []))
        best_epoch, best_val = tr.get("best_epoch"), tr.get("best_val_macro_f1")
    else:
        tr = train_model(cfg, split_df, seed, best_path, lr, model_name_or_path, tokenizer, model, log)
        history, best_epoch, best_val = tr["history"], tr["best_epoch"], tr["best_val_macro_f1"]

    per, summ, preds = evaluate_checkpoint(cfg, split_df, best_path, "test")   # jedno vyhodnotenie testu pre seed
    lo, hi = bootstrap_ci(preds.label.values, preds.pred.values, lambda a, b: f1_score(a, b, average="macro"))
    summ.update({"macro_f1_ci95": [lo, hi], "best_epoch": best_epoch, "best_val_macro_f1": best_val,
                 "learning_rate": lr, "seed": seed, "dataset": cfg.dataset, "model": cfg.model})
    preds.to_csv(os.path.join(run_dir, "test_predictions.csv"), index=False)
    per.to_csv(os.path.join(run_dir, "per_class.csv"), index=False)
    history.to_csv(os.path.join(run_dir, "history.csv"), index=False)
    with open(os.path.join(run_dir, "metrics.json"), "w") as fh:
        json.dump(summ, fh, indent=2, default=float)
    hf_id = MODELS[cfg.model]["hf_id"]
    save_run_manifest(os.path.join(run_dir, "manifest.json"), cfg,
                      {"seed": seed, "learning_rate": lr, "split_hash": df_fingerprint(split_df, ("id", "split")),
                       "base_model": hf_id, "base_model_sha": resolve_model_sha(hf_id, cfg.model_revision),
                       "tuning": {k: v for k, v in (tuning or {}).items() if k != "train_info"},
                       "effective_batch_size": cfg.effective_batch_size,
                       "grad_accum_steps": cfg.effective_batch_size // cfg.batch_size,
                       "reused_tuning_checkpoint": bool(existing_ckpt)})
    return {"summary": summ, "per_class": per, "history": history, "predictions": preds, "model_path": best_path}


def tune_learning_rate(cfg: Config, split_df: pd.DataFrame, tune_dir: str, ckpt_root: str,
                       log: Callable = print) -> Tuple[float, pd.DataFrame, dict]:
    """[B5] Ladenie learning rate rovnakým postupom a rozpočtom pre každý model:
    mriežka cfg.lr_grid × 1 seed (cfg.tune_seed), max. cfg.max_epochs s early stoppingom,
    kritérium = najlepšie validation macro-F1. Test sa NEPOUŽÍVA [B6].
    Rozpočet = |lr_grid| tréningov na model × dataset (rovnaký pre SlovakBERT aj XLM-R);
    reportuje sa celá tabuľka (Dodge et al., 2019 – reportovať validation výsledky a rozpočet).

    Ukladanie: metriky každého lr na Drive (tune_dir, pokračuje sa po odpojení), checkpointy iba
    lokálne (ckpt_root, napr. /content/tune_ckpt) – na Drive by sa 3 × 1,1 GB pre XLM-R nezmestili.
    Vracia (najlepšie lr, tabuľka, info víťaza vrátane cesty k lokálnemu checkpointu, ak ešte existuje)."""
    os.makedirs(tune_dir, exist_ok=True)
    rows = []
    for lr in cfg.lr_grid:
        mpath = os.path.join(tune_dir, f"lr{lr:g}.json")
        ckpt = os.path.join(ckpt_root, cfg.dataset, cfg.model, f"lr{lr:g}")
        if os.path.exists(mpath):
            info = json.load(open(mpath))
        else:
            tr = train_model(cfg, split_df, cfg.tune_seed, ckpt, lr, log=log)
            info = {"learning_rate": lr, "seed": cfg.tune_seed, "best_epoch": tr["best_epoch"],
                    "best_val_macro_f1": tr["best_val_macro_f1"], "history": tr["history"].to_dict("records"),
                    "effective_batch_size": tr["effective_batch_size"], "grad_accum_steps": tr["grad_accum_steps"]}
            with open(mpath, "w") as fh:
                json.dump(info, fh, indent=1, default=float)
        info["ckpt"] = ckpt if os.path.exists(os.path.join(ckpt, "config.json")) else None
        rows.append(info)
    tab = pd.DataFrame([{k: r[k] for k in ("learning_rate", "best_epoch", "best_val_macro_f1")} for r in rows])
    # pri zhode rozhoduje menšie lr (stabilnejšie dolaďovanie) – pravidlo stanovené vopred
    win = sorted(rows, key=lambda r: (-r["best_val_macro_f1"], r["learning_rate"]))[0]
    tab["selected"] = tab.learning_rate == win["learning_rate"]
    tab.to_csv(os.path.join(tune_dir, "tuning_table.csv"), index=False)
    return float(win["learning_rate"]), tab, {"train_info": win, "ckpt": win["ckpt"], "grid": list(cfg.lr_grid),
                                               "criterion": "max validation macro-F1, tie -> smaller lr"}


def majority_baseline(split_df: pd.DataFrame) -> dict:
    """Triviálny referenčný bod pre RQ1: vždy väčšinová trieda z train. Macro-F1 ukáže, o koľko
    sú transformery lepšie ako 'nič sa nenaučiť' (dôležité najmä pri nevyváženom hate_speech_slovak).
    TF-IDF baseline sa podľa [B13] vynecháva – neprispieva k hlavnej otázke DP (validácia XAI)."""
    from sklearn.metrics import accuracy_score, f1_score
    maj = int(split_df[split_df.split == "train"].label.mode()[0])
    te = split_df[split_df.split == "test"]
    yhat = np.full(len(te), maj)
    return {"majority_class": maj, "macro_f1": f1_score(te.label, yhat, average="macro"),
            "accuracy": accuracy_score(te.label, yhat), "n_test": len(te)}


def near_duplicates(split_df: pd.DataFrame, thresholds: Sequence[float] = (0.80, 0.90, 0.95),
                    ngram_range: Tuple[int, int] = (3, 5), chunk: int = 512) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """[B2] Takmer-duplicity medzi testom a train+validation (iba MERANIE – split sa NEMENÍ, aby
    zostal fixný [B3]). make_split odstraňuje presné duplicity a duplicity po normalizácii; texty
    líšiace sa preklepom, slovom navyše alebo emoji tam môžu zostať.

    Podobnosť = kosínus TF-IDF vektorov znakových n-gramov (3–5, analyzer 'char_wb') nad
    normalizovaným textom (norm_key). Pre každý testovací text sa nájde najpodobnejší text
    z train+validation. Prah je heuristika, preto sa reportuje pre viac hodnôt.

    Vracia (súhrn podľa prahu, tabuľka pre každý testovací text: id, max_sim, id_nn, label,
    label_nn). Stĺpec max_sim sa použije na citlivostnú analýzu: metriky RQ1 bez takmer-duplicít."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    tr = split_df[split_df.split != "test"]
    te = split_df[split_df.split == "test"]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, min_df=1, sublinear_tf=True)
    A = vec.fit_transform(tr.text.map(norm_key))
    B = vec.transform(te.text.map(norm_key))
    best_sim = np.zeros(B.shape[0]); best_idx = np.zeros(B.shape[0], dtype=int)
    for i in range(0, B.shape[0], chunk):            # po blokoch – matica test × train je veľká
        S = (B[i:i + chunk] @ A.T).toarray()          # riadky sú L2-normované -> súčin = kosínus
        best_idx[i:i + chunk] = S.argmax(1); best_sim[i:i + chunk] = S.max(1)
    pairs = pd.DataFrame({"id": te.id.values, "label": te.label.values, "max_sim": best_sim,
                          "id_nn": tr.id.values[best_idx], "label_nn": tr.label.values[best_idx],
                          "text": te.text.values, "text_nn": tr.text.values[best_idx]})
    rows = []
    for t in thresholds:
        m = pairs.max_sim >= t
        rows.append({"threshold": t, "n_test_near_dup": int(m.sum()), "share_test": float(m.mean()),
                     "label_agree_share": float((pairs.label[m] == pairs.label_nn[m]).mean()) if m.any() else np.nan})
    return pd.DataFrame(rows), pairs.sort_values("max_sim", ascending=False).reset_index(drop=True)


def metrics_without_near_dups(preds: pd.DataFrame, pairs: pd.DataFrame, threshold: float = 0.90) -> dict:
    """[B2] Citlivostná analýza RQ1: macro-F1 na celom teste vs. na teste bez takmer-duplicít
    (max_sim ≥ threshold). Ak je rozdiel malý, takmer-duplicity výsledok neskresľujú."""
    from sklearn.metrics import f1_score
    drop = set(pairs.loc[pairs.max_sim >= threshold, "id"])
    keep = preds[~preds.id.isin(drop)]
    return {"threshold": threshold, "n_all": len(preds), "n_kept": len(keep),
            "macro_f1_all": f1_score(preds.label, preds.pred, average="macro"),
            "macro_f1_without_near_dups": f1_score(keep.label, keep.pred, average="macro")}


# ----------------------------------------------------------------------------------------------
# 4. Spoločná jednotka vysvetlenia + predikčná funkcia
# ----------------------------------------------------------------------------------------------

def segment(text: str) -> List[Tuple[int, int]]:
    """Slová, interpunkcia a emoji ako samostatné jednotky (char spany)."""
    return [(m.start(), m.end()) for m in UNIT_RE.finditer(text)]


def render_units(text: str, spans: Sequence[Tuple[int, int]], keep: Sequence[bool],
                 replace_token: Optional[str] = None) -> str:
    """Zostaví text z jednotiek. Odstránená jednotka sa vymaže (replace_token=None) alebo nahradí
    tokenom, napr. '<mask>' (citlivostná analýza faithfulness). Medzera sa vloží tam, kde bola
    v origináli; okolo náhradného tokenu vždy."""
    parts: List[str] = []
    for (a, b), k in zip(spans, keep):
        if k:
            piece, spaced = text[a:b], a > 0 and text[a - 1].isspace()
        elif replace_token is not None:
            piece, spaced = replace_token, True
        else:
            continue
        if parts and (spaced or parts[-1] == replace_token):
            parts.append(" ")
        parts.append(piece)
    return "".join(parts)


class Predictor:
    """Obal modelu: zoznam textov -> pravdepodobnosti (N x 2). Počíta aj počet volaní modelu."""

    def __init__(self, model, tokenizer, max_length: int = 128, batch_size: int = 64, device: Optional[str] = None):
        import torch
        self.torch = torch
        self.model = model.eval()
        self.tok = tokenizer
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.n_calls = 0
        self.cache: Dict[str, np.ndarray] = {}   # text -> pravdepodobnosti; maže sa po každom vzorku

    def clear_cache(self) -> None:
        self.cache = {}

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        texts = [t if t.strip() else "" for t in texts]
        todo = list(dict.fromkeys(t for t in texts if t not in self.cache))
        for i in range(0, len(todo), self.batch_size):
            b = todo[i:i + self.batch_size]
            e = self.tok(b, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
            with torch.no_grad():
                logits = self.model(**{k: v.to(self.device) for k, v in e.items()}).logits
            for t, p in zip(b, torch.softmax(logits.float(), -1).cpu().numpy()):
                self.cache[t] = p
            self.n_calls += len(b)
        return np.stack([self.cache[t] for t in texts]) if texts else np.zeros((0, 2))

    def n_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=True, truncation=False)["input_ids"])


def mask_predict_fn(predictor: Predictor, text: str, spans, target: int) -> Callable[[np.ndarray], np.ndarray]:
    """f(M) pre binárne masky M (n x d): pravdepodobnosť cieľovej triedy pre text z ponechaných jednotiek."""
    def f(M: np.ndarray) -> np.ndarray:
        M = np.atleast_2d(M)
        texts = [render_units(text, spans, row > 0.5) for row in M]
        return predictor(texts)[:, target]
    return f


# ----------------------------------------------------------------------------------------------
# 5. XAI metódy (úloha 6)
# ----------------------------------------------------------------------------------------------

def explain_lime(predictor: Predictor, text: str, target: int, num_samples: int = 500,
                 kernel_width: float = 25.0, seed: int = 0) -> Dict:
    """LIME (Ribeiro et al., 2016) – rovnaká schéma vzorkovania ako LimeTextExplainer
    (počet odstránených jednotiek ~ U{1..d-1}, kosínusová vzdialenosť * 100, exponenciálne jadro),
    ale s vlastným segmenterom a vymazaním jednotky namiesto náhradného tokenu."""
    from lime.lime_base import LimeBase
    from sklearn.metrics.pairwise import cosine_distances
    spans = segment(text); d = len(spans)
    rng = np.random.RandomState(seed)
    f = mask_predict_fn(predictor, text, spans, target)
    data = np.ones((num_samples, d))
    sizes = rng.randint(1, max(d, 2), num_samples - 1)
    for i, s in enumerate(sizes, start=1):
        off = rng.choice(d, min(s, d), replace=False)
        data[i, off] = 0
    yss = f(data)
    distances = cosine_distances(data, data[0:1]).ravel() * 100
    kernel = lambda dist: np.sqrt(np.exp(-(dist ** 2) / kernel_width ** 2))
    base = LimeBase(kernel, random_state=rng)
    labels = np.stack([1 - yss, yss], axis=1)
    intercept, exp, score, local_pred = base.explain_instance_with_data(
        data, labels, distances, 1, num_features=d, feature_selection="none")
    scores = np.zeros(d)
    for j, w in exp:
        scores[j] = w
    return {"scores": scores, "spans": spans, "meta": {"surrogate_r2": float(score), "intercept": float(intercept),
                                                     "n_model_calls": num_samples}}


def _contiguous_linkage(d: int) -> np.ndarray:
    Z: List[List[float]] = []
    nxt = [d]

    def build(lo, hi):
        if hi - lo == 1:
            return lo, 1
        mid = (lo + hi) // 2
        a, na = build(lo, mid); b, nb = build(mid, hi)
        idx = nxt[0]; nxt[0] += 1
        Z.append([a, b, float(hi - lo), na + nb])
        return idx, na + nb
    build(0, d)
    return np.array(Z, dtype=float)


def explain_shap(predictor: Predictor, text: str, target: int, max_evals: int = 500, seed: int = 0) -> Dict:
    """SHAP – Partition explainer (Owenove hodnoty nad súvislou hierarchiou jednotiek, ako pri
    shap.maskers.Text), referencia = všetky jednotky odstránené. Vlastný segmenter zaručuje rovnaké
    jednotky ako LIME a IG."""
    import shap
    spans = segment(text); d = len(spans)
    f = mask_predict_fn(predictor, text, spans, target)
    if d == 1:
        full, empty = f(np.ones((1, 1)))[0], f(np.zeros((1, 1)))[0]
        return {"scores": np.array([full - empty]), "spans": spans, "meta": {"base_value": float(empty)}}
    np.random.seed(seed)
    masker = shap.maskers.Partition(np.zeros((1, d)), clustering=_contiguous_linkage(d))
    ex = shap.explainers.Partition(f, masker)
    sv = ex(np.ones((1, d)), max_evals=max_evals, silent=True)
    base = np.ravel(sv.base_values)[0]
    vals = np.asarray(sv.values[0], dtype=float)
    return {"scores": vals, "spans": spans,
            "meta": {"base_value": float(base), "efficiency_gap": float(vals.sum() + base - f(np.ones((1, d)))[0])}}


def _ig_inputs(model, tokenizer, text: str, max_length: int, baseline: str):
    """Embeddingy vstupu a baseline. Špeciálne tokeny (<s>, </s>) zostávajú v baseline nezmenené,
    ostatné tokeny sa nahradia podľa `baseline`:
      'zero' – nulový vektor,  'pad' / 'unk' / 'mask' – embedding daného tokenu,
      'mean' – priemerný riadok matice embeddingov."""
    import torch
    device = next(model.parameters()).device
    enc = tokenizer(text, truncation=True, max_length=max_length, return_offsets_mapping=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    ids = enc["input_ids"].to(device); att = enc["attention_mask"].to(device)
    emb_layer = model.get_input_embeddings()
    with torch.no_grad():
        x = emb_layer(ids).detach()
        if baseline == "zero":
            b = torch.zeros_like(x)
        elif baseline in ("pad", "unk", "mask"):
            tid = getattr(tokenizer, f"{baseline}_token_id")
            b = emb_layer(torch.full_like(ids, tid)).detach()
        elif baseline == "mean":
            b = emb_layer.weight.mean(0).detach().view(1, 1, -1).expand_as(x).clone()
        else:
            raise ValueError(f"neznáma IG baseline: {baseline}")
    special = torch.tensor([o[0] == o[1] for o in offsets], device=device).view(1, -1, 1)
    return x, torch.where(special, x, b), att, offsets


def ig_baseline_diagnostics(model, tokenizer, texts: Sequence[str], max_length: int = 128,
                            candidates: Sequence[str] = ("zero", "pad", "unk", "mask", "mean")) -> pd.DataFrame:
    """[B9-10] DIAGNOSTIKA IG baseline na VALIDATION textoch – nič sa tu nevyberá.

    IG vysvetľuje rozdiel f(x) − f(x'), atribúcie sa sčítajú presne na tento rozdiel (completeness,
    Sundararajan et al., 2017). Ak je f(x') pre toxickú triedu vysoké (pilot: nulová baseline
    u SlovakBERT p ≈ 0,81–0,99), IG pri toxických textoch rozdeľuje iba malý rozdiel a vysvetľuje
    vzťah k nevhodnej referencii. Preto sa f(x') pri každej baseline reportuje.

    Prečo sa baseline NEVYBERÁ podľa p ≈ 0,5 (zrušená oprava 3 z v2): (a) baseline má reprezentovať
    absenciu informácie, nie dosahovať zvolené skóre – výber podľa výstupu modelu robí z baseline
    laditeľný parameter; (b) rôzna baseline pre každý model by v RQ3 zmiešala vplyv modelu
    s vplyvom baseline. Baseline mení výsledok IG podstatne (Sturmfels, Lundberg & Lee, 2020;
    Haug et al., 2021), preto: jedna vopred odôvodnená baseline pre oba modely (<mask>, pozri
    Config.ig_baseline) + ostatné ako analýza citlivosti.

    Tabuľka zároveň empiricky ukáže, či je 'pad' totožná so 'zero' (L1 norma riadku <pad>)."""
    import torch
    model.eval(); rows = []
    for c in candidates:
        p1 = []
        for t in texts:
            _, base, att, _ = _ig_inputs(model, tokenizer, t, max_length, c)
            with torch.no_grad():
                p1.append(torch.softmax(model(inputs_embeds=base, attention_mask=att).logits.float(), -1)[0, 1].item())
        p1 = np.array(p1)
        # [Q1] extrémna predikcia baseline (p < 0,1 alebo p > 0,9) – baseline nie je neutrálna; IG potom
        # vysvetľuje rozdiel voči výrazne „toxickej“/„netoxickej“ referencii (uviesť pri interpretácii)
        rows.append({"baseline": c, "mean_p1": p1.mean(), "sd_p1": p1.std(), "min_p1": p1.min(), "max_p1": p1.max(),
                     "share_p1_gt_0.5": float((p1 > 0.5).mean()),
                     "share_extreme": float(((p1 < 0.1) | (p1 > 0.9)).mean())})
    emb = model.get_input_embeddings().weight
    tab = pd.DataFrame(rows)
    tab.attrs["pad_row_l1"] = float(emb[tokenizer.pad_token_id].detach().abs().sum())
    return tab


def explain_ig(model, tokenizer, text: str, target: int, max_length: int = 128, n_steps: int = 50,
               escalation: Sequence[int] = (150, 300), tol: float = 0.05, baseline: str = "zero") -> Dict:
    """Integrated Gradients (Sundararajan et al., 2017): integrál gradientov pravdepodobnosti
    cieľovej triedy pozdĺž priamky od baseline k vstupu v priestore slovných embeddingov.
    Baseline: pozri _ig_inputs; hlavná je Config.ig_baseline = 'mask' pre oba modely [B9-10].
    Atribúcie subwordov sa sčítajú do jednotiek segmentera cez offset_mapping.
    Kontroluje sa completeness: |sum(attr) - (F(x) - F(x'))| <= tol, inak sa zvýši n_steps
    (escalation=() => pevný počet krokov). V meta sa uloží aj podiel |atribúcie| na tokenoch, ktoré
    nepatria žiadnej jednotke (napr. samostatný '▁' v XLM-R) – kontrola, že agregácia nič nestráca."""
    import torch
    from captum.attr import IntegratedGradients
    model.eval()
    x, base, att, offsets = _ig_inputs(model, tokenizer, text, max_length, baseline)

    def fwd(inp):
        logits = model(inputs_embeds=inp, attention_mask=att.expand(inp.shape[0], -1)).logits
        return torch.softmax(logits.float(), -1)[:, target]

    ig = IntegratedGradients(fwd)
    with torch.no_grad():
        fx, fb = fwd(x).item(), fwd(base).item()
    steps_used, delta, attr = None, None, None
    for steps in [n_steps, *escalation]:
        a, dlt = ig.attribute(x, baselines=base, n_steps=steps, internal_batch_size=16,
                              return_convergence_delta=True)
        attr, delta, steps_used = a, float(dlt.abs().item()), steps
        if delta <= tol:
            break
    tok_scores = attr.sum(-1)[0].detach().cpu().numpy()
    spans = segment(text)
    scores = np.zeros(len(spans))
    unassigned = 0.0
    for (a0, b0), s in zip(offsets, tok_scores):
        if a0 == b0:
            continue          # špeciálne tokeny <s>, </s> – v baseline nezmenené, atribúcia ~ 0
        for j, (a, b) in enumerate(spans):
            if a0 < b and b0 > a:  # prekryv subwordu s jednotkou
                scores[j] += s
                break
        else:
            unassigned += abs(float(s))
    total = float(np.abs(tok_scores).sum()) or 1.0
    return {"scores": scores, "spans": spans,
            "meta": {"n_steps": steps_used, "completeness_delta": delta, "completeness_ok": delta <= tol,
                     "f_x": fx, "f_baseline": fb, "baseline": baseline, "unassigned_share": unassigned / total}}


# ----------------------------------------------------------------------------------------------
# 6. Metriky kvality vysvetlení (úloha 7)
# ----------------------------------------------------------------------------------------------

def k_values(n: int, fracs: Sequence[float]) -> List[int]:
    """[B7] k = ceil(p · d), aspoň 1 a najviac d jednotiek (d = počet jednotiek textu)."""
    return [min(n, max(1, math.ceil(p * n))) for p in fracs]


def rank_units(scores: np.ndarray) -> np.ndarray:
    """[B7] JEDINÁ definícia poradia „top-k“ v celej knižnici (faithfulness, krivky, zhoda):
    zostupne podľa ZNAMIENKOVEJ atribúcie voči vysvetľovanej triede c* (najviac podporujúce c*
    sú prvé; jednotky pôsobiace proti c* sú na konci, nie podľa |e|). Zhody (ties, napr. viac
    nulových skóre) sa riešia deterministicky podľa pozície v texte (stabilné triedenie)."""
    return np.argsort(-np.asarray(scores, float), kind="stable")


def faithfulness_metrics(predictor: Predictor, text: str, spans, scores: np.ndarray, target: int,
                         fracs=(0.01, 0.05, 0.10, 0.20, 0.50), n_random: int = 10, seed: int = 0,
                         replace_token: Optional[str] = None) -> Dict:
    """ERASER (DeYoung et al., 2020), rovnice 1–3, adaptované na súvislé atribúcie:
       comprehensiveness_k = p(x) - p(x \\ top_k)        (vyššie = vernejšie)
       sufficiency_k      = p(x) - p(top_k)              (nižšie = vernejšie)
       AOPC = priemer cez k ∈ {1,5,10,20,50 %} jednotiek (k = ceil(p · d), k_values).
    [B7] Presná definícia:
      * c* = trieda predikovaná na PÔVODNOM texte x; p(·) = p(c* | ·) vo všetkých perturbáciách,
        aj keď sa po odstránení jednotiek predikcia preklopí (target sa nikdy neprepočítava),
      * top_k = prvých k jednotiek podľa rank_units (znamienková atribúcia, deterministické ties),
      * pri predikcii „netoxické“ sa vysvetľuje trieda 0 – metriky sú symetrické pre obe triedy.
    Random baseline = priemer z n_random náhodných poradí (rovnaké k). Reportuje sa aj rozdiel
    oproti nej: comp_gain = comp - comp_rand (> 0 => lepšie ako náhoda), suff_gain = suff_rand - suff.
    replace_token=None: odstránenie = vymazanie (primárne); '<mask>': náhrada tokenom (citlivostná
    analýza – vymazanie vytvára vstupy mimo distribúcie a zvýhodňuje LIME/SHAP, ktoré sa učia
    z vymazaných variantov)."""
    d = len(spans)
    ks = k_values(d, fracs)
    order = rank_units(scores)
    rng = np.random.default_rng(seed)
    orders = [order] + [rng.permutation(d) for _ in range(n_random)]
    texts = [text]
    for o in orders:
        for k in ks:
            keep_c = np.ones(d, bool); keep_c[o[:k]] = False
            keep_s = np.zeros(d, bool); keep_s[o[:k]] = True
            texts += [render_units(text, spans, keep_c, replace_token), render_units(text, spans, keep_s, replace_token)]
    p = predictor(texts)[:, target]
    px = p[0]
    vals = p[1:].reshape(len(orders), len(ks), 2)
    comp = px - vals[:, :, 0]
    suff = px - vals[:, :, 1]
    res = {"p_x": float(px), "ks": ks,
           "comp_aopc": float(comp[0].mean()), "suff_aopc": float(suff[0].mean()),
           "comp_aopc_random": float(comp[1:].mean()), "suff_aopc_random": float(suff[1:].mean())}
    res["comp_gain"] = res["comp_aopc"] - res["comp_aopc_random"]
    res["suff_gain"] = res["suff_aopc_random"] - res["suff_aopc"]
    for i, f_ in enumerate(fracs):
        res[f"comp@{int(f_*100)}%"] = float(comp[0, i]); res[f"suff@{int(f_*100)}%"] = float(suff[0, i])
    return res


def deletion_curve(predictor: Predictor, text: str, spans, scores, target: int) -> np.ndarray:
    """MoRF krivka: p(c*) po odstránení 0..d najdôležitejších jednotiek (na grafy a NAOPC)."""
    d = len(spans); order = rank_units(scores)
    texts = []
    for k in range(d + 1):
        keep = np.ones(d, bool); keep[order[:k]] = False
        texts.append(render_units(text, spans, keep))
    return predictor(texts)[:, target]


def aopc_full(curve: np.ndarray) -> float:
    """AOPC comprehensiveness cez všetky kroky k = 1..d: (1/d) Σ_k [p(x) - p(x bez top-k)]."""
    return float(np.mean(curve[0] - curve[1:])) if len(curve) > 1 else float("nan")


def naopc_bounds(predictor: Predictor, text: str, spans, target: int, beam: int = 5) -> Tuple[float, float]:
    """Dolná a horná hranica AOPC (comprehensiveness) pre daný model a text – beam search podľa
    Edin et al. (2025), NAOPC_beam; algoritmus prevzatý z https://github.com/JoakimEdin/naopc (MIT),
    prispôsobený na naše jednotky a vymazanie (pôvodný kód nahrádza tokeny modelu).
    Stav = množina už odstránených jednotiek; z rovnakých množín sa drží iba najlepšie skóre
    (budúce kroky závisia iba od množiny). Cena ≈ beam · d² / 2 predikcií na hranicu."""
    d = len(spans)
    px = predictor([text])[0, target]

    def search(maximize: bool) -> float:
        beams = {frozenset(): 0.0}
        for _ in range(d):
            cand: Dict[frozenset, float] = {}
            items = [(s, sc, j) for s, sc in beams.items() for j in range(d) if j not in s]
            texts = []
            for s, _, j in items:
                keep = np.ones(d, bool); keep[list(s | {j})] = False
                texts.append(render_units(text, spans, keep))
            p = predictor(texts)[:, target]
            for (s, sc, j), pj in zip(items, p):
                ns, val = s | {j}, sc + (px - pj)
                if ns not in cand or (val > cand[ns] if maximize else val < cand[ns]):
                    cand[ns] = val
            best = sorted(cand.items(), key=lambda kv: kv[1], reverse=maximize)[:beam]
            beams = dict(best)
        return max(beams.values()) / d if maximize else min(beams.values()) / d

    return search(False), search(True)


def naopc(aopc: float, lower: float, upper: float) -> float:
    """NAOPC = (AOPC - dolná) / (horná - dolná) ∈ [0, 1]; porovnateľné medzi modelmi (Edin et al., 2025).
    Beam search hranice iba aproximuje, preto sa výsledok oreže na [0, 1]."""
    if not np.isfinite(lower) or upper - lower < 1e-9:
        return float("nan")
    return float(np.clip((aopc - lower) / (upper - lower), 0.0, 1.0))


def _spearman(a, b) -> float:
    from scipy.stats import spearmanr
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def _topk(scores, k):
    return set(rank_units(scores)[:k].tolist())


def pairwise_agreement(a: np.ndarray, b: np.ndarray, k: int) -> Dict[str, float]:
    """Spearman ρ celého poradia, Jaccard@k top-k množín a rank agreement@k
    (podiel pozícií 1..k s rovnakou jednotkou; v DP Voloshynej citované podľa Schwarzschild et al., 2023 –
    primárny zdroj definície treba overiť)."""
    ta, tb = _topk(a, k), _topk(b, k)
    oa = rank_units(a)[:k]; ob = rank_units(b)[:k]
    return {"spearman": _spearman(a, b), "jaccard@k": len(ta & tb) / len(ta | tb),
            "rank_agreement@k": float(np.mean(oa == ob))}


def _l2_dir_change(a: np.ndarray, b: np.ndarray) -> float:
    """||a/||a|| − b/||b|| ||_2 ∈ [0, 2]: zmena smeru vysvetlenia nezávislá od jeho mierky."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.linalg.norm(a / na - b / nb)) if na > 0 and nb > 0 else float("nan")


# [B8] Tri (resp. štyri) ODDELENÉ vlastnosti, ktoré sa v pilote miešali pod názvom „stabilita“:
#   1. opakovateľnosť (repeatability) – rovnaký vstup, model aj nastavenie, iný náhodný seed
#      vysvetľovača. Porovnáva sa iba medzi STOCHASTICKÝMI metódami (LIME vs. SHAP) [P2]. IG je pri
#      rovnakom modeli, vstupe, baseline a n_steps deterministický – hodnota 1 by bola vlastnosť
#      algoritmu, nie „lepšia opakovateľnosť“, preto IG v tejto vlastnosti nie je. SHAP Partition je
#      deterministický iba čiastočne (náhodné riešenie zhôd vo fronte priorít pri obmedzenom
#      max_evals) – preto sa meria, nepredpokladá.
#   2. citlivosť na nastavenie (sensitivity) – zmena hyperparametra vysvetľovača (LIME num_samples,
#      SHAP max_evals, IG baseline a n_steps). Každá metóda má iné parametre, preto sa reportuje
#      ZVLÁŠŤ po metódach a NEPOROVNÁVA sa ako jedno spoločné číslo.
#   3. robustnosť voči vstupu (robustness) – významovo neutrálna zmena textu, rovnaká pre všetky
#      metódy aj modely [B11]; porovnateľná medzi metódami.
#   4. stabilita naprieč seedmi tréningu (cross-seed, RQ3) – vlastnosť dvojice model + metóda.
#      [P3] Primárne iba texty, kde modely zo seedov 42/43/44 predikujú TÚ ISTÚ triedu – ak sa zmení
#      samotná predikcia, veľká zmena vysvetlenia nie je automaticky nestabilita XAI. Texty so
#      zmenou predikcie sa evidujú zvlášť (cross_seed_summary).
# Všetky používajú tie isté miery zhody (pairwise_agreement + L2 zmena smeru), aby boli čísla
# v rámci jednej vlastnosti porovnateľné.

def repeatability_metrics(runs: List[np.ndarray], k: int) -> Dict[str, float]:
    """[B8-1] Opakovateľnosť: priemer párových zhôd cez všetky dvojice behov s rôznym seedom
    vysvetľovača + relatívna SD atribúcií (SD cez behy / priemerná |e|)."""
    pairs = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            r = pairwise_agreement(runs[i], runs[j], k); r["l2_change"] = _l2_dir_change(runs[i], runs[j])
            pairs.append(r)
    out = pd.DataFrame(pairs).mean(numeric_only=True).to_dict()
    sd = np.stack(runs).std(0) / (np.abs(np.stack(runs)).mean() + 1e-12)
    out["rel_sd"] = float(sd.mean()); out["n_runs"] = len(runs)
    return out


def agreement_vs_reference(ref: np.ndarray, other: np.ndarray, k: int) -> Dict[str, float]:
    """[B8-2] Citlivosť: zhoda vysvetlenia pri inom nastavení s vysvetlením pri hlavnom nastavení."""
    r = pairwise_agreement(ref, other, k); r["l2_change"] = _l2_dir_change(ref, other)
    return r


SK_DIACRITICS = str.maketrans("áäčďéíĺľňóôŕšťúýžÁÄČĎÉÍĹĽŇÓÔŔŠŤÚÝŽ", "aacdeillnoorstuyzAACDEILLNOORSTUYZ")


def perturb(text: str, kind: str, rng: np.random.Generator) -> Optional[str]:
    """Významovo neutrálne perturbácie, ktoré NEMENIA počet jednotiek (zarovnanie podľa indexu):
       'diacritics' – odstránenie diakritiky v 1 náhodnom slove s diakritikou (typické pre SK komentáre),
       'typo'       – výmena dvoch susedných písmen v 1 náhodnom slove dĺžky >= 4,
       'case'       – zmena veľkosti prvého písmena 1 náhodného slova.
    Vracia None, ak perturbáciu nemožno aplikovať."""
    spans = segment(text)
    words = [(a, b) for a, b in spans if text[a:b].isalpha()]
    if kind == "diacritics":
        cand = [(a, b) for a, b in words if text[a:b].translate(SK_DIACRITICS) != text[a:b]]
        if not cand: return None
        a, b = cand[rng.integers(len(cand))]
        new = text[a:b].translate(SK_DIACRITICS)
    elif kind == "typo":
        cand = [(a, b) for a, b in words if b - a >= 4]
        if not cand: return None
        a, b = cand[rng.integers(len(cand))]
        w = list(text[a:b]); i = rng.integers(1, len(w) - 2)
        w[i], w[i + 1] = w[i + 1], w[i]; new = "".join(w)
        if new == text[a:b]: return None
    elif kind == "case":
        if not words: return None
        a, b = words[rng.integers(len(words))]
        w = text[a:b]; new = (w[0].lower() if w[0].isupper() else w[0].upper()) + w[1:]
    else:
        raise ValueError(kind)
    out = text[:a] + new + text[b:]
    return out if len(segment(out)) == len(spans) else None


def robustness_pair(e_orig: np.ndarray, e_pert: np.ndarray, k: int) -> Dict[str, float]:
    """Robustnosť: porovnanie vysvetlenia originálu a perturbovaného vstupu (index-zarovnané),
    LEN ak sa predikovaná trieda nezmenila. Okrem zhody poradia aj zmena smeru vysvetlenia
    ||e/||e|| - e'/||e'|| ||_2 ∈ [0, 2] (diskrétna obdoba lokálnej Lipschitzovej odhadu; Alvarez-Melis &
    Jaakkola, 2018). Normalizácia je oprava po pilote: pri vysvetleniach s takmer nulovou normou
    dávala nenormalizovaná zmena extrémy (až 11).
    [B11] Pozn. k interpretácii: pri stochastickom LIME obsahuje zmena vysvetlenia aj vlastný šum
    vzorkovania. Robustnosť LIME sa preto v summarize_xai porovnáva s jeho opakovateľnosťou
    („dno šumu“) – zmysluplná je až zmena NAD úrovňou opakovateľnosti."""
    r = pairwise_agreement(e_orig, e_pert, k)
    r["l2_change"] = _l2_dir_change(e_orig, e_pert)
    return r


def _id_seed(*parts) -> int:
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def shared_perturbations(text: str, sample_id, kinds: Sequence[str], seed: int = 42) -> Dict[str, Optional[str]]:
    """Jedna perturbácia na text a typ – rovnaká pre všetky metódy aj modely (oprava po pilote,
    kde sa losovala zvlášť pre každú metódu). Generátor závisí iba od (seed, id, typ)."""
    return {kind: perturb(text, kind, np.random.default_rng(_id_seed(seed, sample_id, kind))) for kind in kinds}


def compactness_metrics(scores: np.ndarray) -> Dict[str, float]:
    """Objektívne proxy interpretovateľnosti (bez používateľskej štúdie) – Co-12 'Compactness'
    (Nauta et al., 2023): koncentrácia absolútnej atribúcie.
       gini        – 0 = rovnomerne rozložené, 1 = celá váha na jednej jednotke,
       eff_units   – exp(entropia) normovaného |e|: 'efektívny počet' dôležitých jednotiek,
       top20_mass  – podiel |e| v top 20 % jednotiek."""
    a = np.abs(np.asarray(scores, float)); n = len(a)
    if n == 0 or a.sum() == 0:
        return {"gini": float("nan"), "eff_units": float("nan"), "eff_units_rel": float("nan"), "top20_mass": float("nan")}
    s = np.sort(a); cum = np.cumsum(s)
    gini = float((n + 1 - 2 * (cum / cum[-1]).sum()) / n) if n > 1 else 1.0
    p = a / a.sum(); h = -(p[p > 0] * np.log(p[p > 0])).sum()
    k = max(1, math.ceil(0.2 * n))
    return {"gini": gini, "eff_units": float(np.exp(h)), "eff_units_rel": float(np.exp(h) / n),
            "top20_mass": float(np.sort(a)[::-1][:k].sum() / a.sum())}


# ----------------------------------------------------------------------------------------------
# 7. Finálny beh XAI – spoločné texty, pokračovanie po odpojení, súhrny
# ----------------------------------------------------------------------------------------------

def select_shared_ids(test_df: pd.DataFrame, predictors: Dict[str, "Predictor"], n_faith: Optional[int],
                      n_stab: int, seed: int = 42, min_units: int = 3, max_units: int = 60,
                      exclude_ids: Optional[Sequence] = None) -> Tuple[list, list, pd.DataFrame]:
    """Texty pre XAI – SPOLOČNÉ pre všetky modely (oprava po pilote; párové porovnanie modelov v RQ3).
    Spôsobilý text: nie je orezaný ani jedným tokenizérom, má min_units..max_units jednotiek
    a NEBOL použitý v pilote [B6] (exclude_ids – pilot v1 bežal na testovacích textoch a jeho
    výsledky viedli k úpravám metodiky, preto sa tieto texty z finálneho vyhodnotenia vylúčia).
    ids_faith = všetky spôsobilé (n_faith=None) alebo stratifikovaná vzorka;
    ids_stab  = [O3] VOPRED vybraná podmnožina ids_faith veľkosti n_stab, rovnaká pre všetky metódy
                a modely (stabilita, robustnosť, cross-seed); zoznam sa ukladá na Drive.
    Stratifikácia podľa skutočného labelu × dĺžkového pásma (< 5 / 5–15 / > 15 jednotiek), nie podľa
    TP/TN/FP/FN – výsledok predikcie sa líši medzi modelmi a pilot so 4 × 25 % nadreprezentoval chyby.
    Výber nezávisí od žiadneho výsledku XAI (iba od textu a labelu)."""
    t = test_df[["id", "text", "label"]].copy()
    t["n_units"] = t.text.map(lambda x: len(segment(x)))
    ok = t.n_units.between(min_units, max_units)
    for name, pr in predictors.items():
        t[f"n_tok_{name}"] = t.text.map(pr.n_tokens)
        ok &= t[f"n_tok_{name}"] <= pr.max_length
    t["pilot_excluded"] = t.id.isin(set(exclude_ids or []))
    ok &= ~t.pilot_excluded
    t["eligible"] = ok
    el = t[ok].copy()
    el["stratum"] = el.label.astype(str) + "|" + el.n_units.map(length_bucket)

    def strat(df, n):
        if n is None or n >= len(df):
            return df
        frac = n / len(df)
        idx = [i for _, g in df.groupby("stratum") for i in g.sample(max(1, round(len(g) * frac)), random_state=seed).index]
        return df.loc[idx]

    faith = strat(el, n_faith)
    stab = strat(faith, n_stab)
    return sorted(faith.id.tolist()), sorted(stab.id.tolist()), t


def collect_pilot_ids(paths: Sequence[str]) -> List:
    """[B6] Zozbiera ID textov z výstupov pilotu v1 (CSV/JSONL/JSON). Hľadá stĺpec 'id'; ak ho súbor
    nemá, skončí chybou – stĺpec 'sample' z pilotu môže byť poradové číslo, nie ID datasetu."""
    ids = set()
    for p in paths:
        if p.endswith(".jsonl"):
            df = pd.read_json(p, lines=True)
        elif p.endswith(".json"):
            obj = json.load(open(p))
            df = pd.DataFrame(obj if isinstance(obj, list) else obj.get("ids", obj))
        else:
            df = pd.read_csv(p)
        if "id" not in df.columns:
            raise ValueError(f"{p}: chýba stĺpec 'id' (stĺpce: {list(df.columns)}) – skontroluj ručne.")
        ids |= set(df["id"].tolist())
    return sorted(ids)


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def _append_jsonl(path: str, rows: List[dict]) -> None:
    # ak predchádzajúci zápis prerušilo odpojenie (posledný riadok bez '\n'), začne sa novým riadkom,
    # aby sa nový záznam „neprilepil“ k neúplnému a nestratil
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, "rb") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                with open(path, "a", encoding="utf-8") as fa:
                    fa.write("\n")
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=_jsonable) + "\n")
        fh.flush(); os.fsync(fh.fileno())


XAI_TABLES = ("faithfulness", "stability", "robustness", "cross_seed", "explanations", "done")


def read_jsonl(path: str) -> pd.DataFrame:
    """Bezpečné čítanie JSONL: chýbajúci/prázdny súbor -> prázdna tabuľka; neúplný posledný riadok
    (Colab odpojený počas zápisu) sa preskočí namiesto pádu."""
    if not os.path.exists(path) or not os.path.getsize(path):
        return pd.DataFrame()
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return pd.DataFrame(rows)


_DEDUP_KEYS = ("id", "method", "kind", "variant", "perturbation", "other_seed", "factor", "n_steps")


def _dedup(df: pd.DataFrame) -> pd.DataFrame:
    """Ak sa Colab odpojil po zápise riadkov textu, ale pred zápisom do done.jsonl, text sa po
    reštarte spracuje znova a jeho riadky by boli v tabuľke dvakrát. Ponechá sa posledný výskyt."""
    keys = [k for k in _DEDUP_KEYS if k in df.columns]
    return df.drop_duplicates(keys, keep="last").reset_index(drop=True) if len(df) and keys else df


def load_xai_results(out_dir: str) -> Dict[str, pd.DataFrame]:
    """Načíta výsledky run_xai. Do súhrnov idú iba texty, ktoré sú úplne hotové (v done.jsonl),
    a bez duplicít po prípadnom prerušení."""
    res = {t: read_jsonl(os.path.join(out_dir, f"{t}.jsonl")) for t in XAI_TABLES}
    done = set(res["done"].id) if len(res["done"]) else set()
    for t in XAI_TABLES:
        if t != "done" and len(res[t]):
            res[t] = _dedup(res[t][res[t].id.isin(done)])
    return res


def run_xai(cfg: Config, model, tokenizer, preds: pd.DataFrame, ids_faith: Sequence, ids_stab: Sequence,
            out_dir: str, seed_models: Optional[Dict[int, Tuple[object, object]]] = None,
            methods: Sequence[str] = ("lime", "shap", "ig"), log: Callable = print, log_every: int = 25) -> Dict[str, pd.DataFrame]:
    """XAI beh pre jeden model × dataset. Výsledky sa zapisujú po každom texte do JSONL v out_dir –
    po odpojení Colabu stačí bunku spustiť znova a pokračuje sa od posledného hotového textu.
    Rovnaká funkcia slúži pre pilot v2 na VALIDATION (preds z evaluate_checkpoint(..., 'validation'))
    aj pre finálny beh na teste [B6].

    Pre každý text z ids_faith: vysvetlenia LIME/SHAP/IG (IG s hlavnou baseline cfg.ig_baseline,
    rovnakou pre oba modely [B9-10]); faithfulness s vymazaním aj s <mask>; AOPC cez celú krivku
    a NAOPC (ak n_units <= naopc_max_units); kompaktnosť.
    Navyše pre ids_stab (rovnaké texty pre všetky metódy aj modely [O3]) štyri oddelené analýzy [B8]:
      stability.jsonl  kind='repeatability' – iný seed vysvetľovača, rovnaké nastavenie (iba LIME, SHAP [P2])
                       kind='sensitivity'   – iné nastavenie vysvetľovača (vs. hlavné nastavenie)
      robustness.jsonl – spoločné perturbácie vstupu; flip modelu sa zaznamená vždy, zhoda
                         vysvetlení iba ak sa predikovaná trieda nezmenila [B11]
      cross_seed.jsonl – ten istý text a c*, model z iného tréningového seedu (RQ3); ukladá sa aj
                         predikcia druhého seedu (pred_other), aby sa dala oddeliť zmena predikcie [P3]."""
    os.makedirs(out_dir, exist_ok=True)
    predictor = Predictor(model, tokenizer, cfg.max_length)
    seed_preds = {s: (Predictor(m, t, cfg.max_length), m, t) for s, (m, t) in (seed_models or {}).items()}
    mask_tok = tokenizer.mask_token
    done_path = os.path.join(out_dir, "done.jsonl")
    done = set()
    if os.path.exists(done_path):
        d0 = read_jsonl(done_path)
        done = set(d0["id"].tolist()) if len(d0) else set()
    stab_set = set(ids_stab)
    P = preds.set_index("id")
    todo = [i for i in ids_faith if i not in done]
    log(f"XAI {cfg.dataset}/{cfg.model}: hotových {len(done)}, zostáva {len(todo)} textov "
        f"(z toho stabilita {len(stab_set - done)}); IG baseline = {cfg.ig_baseline}")
    t_start = time.time()

    def explain(m, text, target, *, pr=None, mdl=None, tok=None, seed=0, num_samples=None, max_evals=None,
                baseline=None, fixed_steps=None):
        pr, mdl, tok = pr or predictor, mdl or model, tok or tokenizer
        if m == "lime":
            return explain_lime(pr, text, target, num_samples or cfg.lime_num_samples, cfg.lime_kernel_width, seed)
        if m == "shap":
            return explain_shap(pr, text, target, max_evals or cfg.shap_max_evals, seed)
        if m == "ig":
            if fixed_steps:
                return explain_ig(mdl, tok, text, target, cfg.max_length, fixed_steps, (), cfg.ig_completeness_tol,
                                  baseline or cfg.ig_baseline)
            return explain_ig(mdl, tok, text, target, cfg.max_length, cfg.ig_n_steps, cfg.ig_steps_escalation,
                              cfg.ig_completeness_tol, baseline or cfg.ig_baseline)
        raise ValueError(m)

    for n_done, sid in enumerate(todo, start=1):
        r = P.loc[sid]
        text, target = r.text, int(r.pred)          # [B7] c* = predikcia na pôvodnom texte
        spans = segment(text); d = len(spans)
        k = max(1, math.ceil(cfg.agree_k_frac * d))  # [B7] top-k pre zhodu vysvetlení
        predictor.clear_cache()
        base = {"id": sid, "label": int(r.label), "pred": target, "outcome": r.outcome, "n_units": d, "k_agree": k}
        faith_rows, stab_rows, rob_rows, cs_rows, expl_rows = [], [], [], [], []
        E = {}
        for m in methods:
            t0 = time.time(); E[m] = explain(m, text, target); E[m]["sec"] = time.time() - t0
        bounds = (float("nan"), float("nan"))
        if d <= cfg.naopc_max_units:
            bounds = naopc_bounds(predictor, text, spans, target, cfg.naopc_beam)
        for m in methods:
            e = E[m]
            # rovnaký seed náhodných poradí pre všetky metódy -> rovnaká random baseline
            fd = faithfulness_metrics(predictor, text, spans, e["scores"], target, cfg.k_fracs,
                                      cfg.random_baseline_perms, seed=_id_seed(cfg.xai_seed, sid))
            fm = faithfulness_metrics(predictor, text, spans, e["scores"], target, cfg.k_fracs,
                                      cfg.random_baseline_perms, seed=_id_seed(cfg.xai_seed, sid), replace_token=mask_tok)
            curve = deletion_curve(predictor, text, spans, e["scores"], target)
            a_full = aopc_full(curve)
            row = {**base, "method": m, "sec": round(e["sec"], 3), **fd,
                   **{f"mask_{kk}": vv for kk, vv in fm.items() if kk not in ("p_x", "ks")},
                   "aopc_full": a_full, "aopc_lower": bounds[0], "aopc_upper": bounds[1],
                   "naopc": naopc(a_full, *bounds), **compactness_metrics(e["scores"]),
                   **{f"meta_{kk}": vv for kk, vv in e["meta"].items()}}
            row.pop("ks", None)
            faith_rows.append(row)
            expl_rows.append({**base, "method": m, "text": text, "units": [text[a:b] for a, b in spans],
                              "scores": e["scores"].tolist()})

        if sid in stab_set:
            # ---- [B8-1] opakovateľnosť: iný seed vysvetľovača, hlavné nastavenie ----
            # [P2] iba stochastické metódy (LIME, SHAP); IG je deterministický a nemeria sa
            for m in [mm for mm in methods if mm in cfg.repeat_methods]:
                n_rep = {"lime": cfg.repeat_lime, "shap": cfg.repeat_shap}[m]
                runs = [E[m]["scores"]] + [explain(m, text, target, seed=s)["scores"] for s in range(1, n_rep)]
                stab_rows.append({**base, "method": m, "kind": "repeatability", "variant": f"{n_rep} seedov",
                                  **repeatability_metrics(runs, k)})
            # ---- [B8-2] citlivosť na nastavenie: každý variant vs. hlavné nastavenie ----
            sens = []
            for f_ in cfg.sens_budget_factors:
                if "lime" in methods:
                    sens.append(("lime", f"num_samples ×{f_}", explain("lime", text, target, num_samples=cfg.lime_num_samples * f_)))
                if "shap" in methods:
                    sens.append(("shap", f"max_evals ×{f_}", explain("shap", text, target, max_evals=cfg.shap_max_evals * f_)))
            if "ig" in methods:
                for b in cfg.ig_baseline_sensitivity:
                    eb = explain("ig", text, target, baseline=b)
                    sens.append(("ig", f"baseline {cfg.ig_baseline}→{b}", eb))
                sens.append(("ig", f"n_steps {cfg.ig_n_steps}+→{cfg.ig_steps_check}",
                             explain("ig", text, target, fixed_steps=cfg.ig_steps_check)))
            for m, vname, ev in sens:
                extra = {}
                if m == "ig":   # f(x') alternatívnej baseline – diagnostika k [B9]
                    extra = {"f_baseline_alt": ev["meta"]["f_baseline"], "completeness_ok_alt": ev["meta"]["completeness_ok"]}
                stab_rows.append({**base, "method": m, "kind": "sensitivity", "variant": vname,
                                  **agreement_vs_reference(E[m]["scores"], ev["scores"], k), **extra})
            # ---- [B11] robustnosť – spoločné perturbácie (rovnaké pre všetky metódy aj modely) ----
            for kind, t2 in shared_perturbations(text, sid, cfg.perturbations, cfg.xai_seed).items():
                if t2 is None:
                    continue
                p2 = predictor([t2])[0]
                flipped = int(p2.argmax()) != target
                for m in methods:
                    row = {**base, "method": m, "perturbation": kind, "pred_flip": flipped,
                           "delta_p": float(abs(p2[target] - faith_rows[0]["p_x"]))}
                    if not flipped:   # vysvetlenie iba pri nezmenenej triede, cieľ = pôvodné c*
                        row.update(robustness_pair(E[m]["scores"], explain(m, t2, target)["scores"], k))
                    rob_rows.append(row)
            # ---- cross-seed (RQ3): ten istý text a cieľová trieda, model z iného tréningového seedu ----
            for s, (pr2, m2, t2k) in seed_preds.items():
                pr2.clear_cache()
                pred_other = int(pr2([text])[0].argmax())
                agree = pred_other == target
                for m in methods:
                    # vysvetľuje sa stále c* hlavného seedu (aj pri zmene predikcie – tie texty sa
                    # v súhrne oddelia [P3])
                    e2 = explain(m, text, target, pr=pr2, mdl=m2, tok=t2k)["scores"]
                    cs_rows.append({**base, "method": m, "other_seed": s, "pred_other": pred_other, "pred_agree": agree,
                                    **pairwise_agreement(E[m]["scores"], e2, k), "l2_change": _l2_dir_change(E[m]["scores"], e2)})

        for name, rows in [("faithfulness", faith_rows), ("stability", stab_rows), ("robustness", rob_rows),
                           ("cross_seed", cs_rows), ("explanations", expl_rows)]:
            if rows:
                _append_jsonl(os.path.join(out_dir, f"{name}.jsonl"), rows)
        _append_jsonl(done_path, [{"id": sid}])   # až po zápise všetkých tabuliek
        if n_done % log_every == 0 or n_done == len(todo):
            el = time.time() - t_start
            log(f"  {n_done}/{len(todo)} textov, {el/60:.1f} min, odhad zvyšku {el/n_done*(len(todo)-n_done)/60:.1f} min")
    return load_xai_results(out_dir)


# ---- [Q3, T1] pilot v2 na VALIDATION: výber výpočtového rozpočtu LIME/SHAP a n_steps IG ----

def budget_pilot(cfg: Config, predictor: "Predictor", preds: pd.DataFrame, ids: Sequence, out_path: str,
                 methods: Sequence[str] = ("lime", "shap"), log: Callable = print) -> pd.DataFrame:
    """[Q3] Krivka konvergencie rozpočtu. Pre každý text a metódu: vysvetlenie pri rozpočte
    základ × f pre f ∈ cfg.budget_grid_factors (seed vysvetľovača 0, ako v hlavnom behu) sa porovná
    s REFERENČNÝM vysvetlením pri základ × cfg.budget_ref_factor (iný seed vysvetľovača, aby sa pri
    LIME nemerala zhoda „sám so sebou“). Základ = cfg.lime_num_samples / cfg.shap_max_evals.
    Výsledky sa zapisujú po textoch do JSONL (pokračuje sa po odpojení). Iba VALIDATION texty."""
    prev = _dedup(read_jsonl(out_path))
    n_exp = len(methods) * len(cfg.budget_grid_factors)          # text je hotový, ak má všetky riadky
    done = set(prev.groupby("id").size().loc[lambda v: v >= n_exp].index) if len(prev) else set()
    P = preds.set_index("id")
    todo = [i for i in ids if i not in done]
    log(f"budget pilot {cfg.dataset}/{cfg.model}: hotových {len(done)}, zostáva {len(todo)}")
    base_budget = {"lime": cfg.lime_num_samples, "shap": cfg.shap_max_evals}
    for sid in todo:
        r = P.loc[sid]; text, target = r.text, int(r.pred)
        d = len(segment(text)); k = max(1, math.ceil(cfg.agree_k_frac * d))
        predictor.clear_cache(); rows = []
        for m in methods:
            ex = (lambda b, sd: explain_lime(predictor, text, target, b, cfg.lime_kernel_width, sd)) if m == "lime" \
                else (lambda b, sd: explain_shap(predictor, text, target, b, sd))
            ref = ex(base_budget[m] * cfg.budget_ref_factor, 10_000)["scores"]
            for f_ in cfg.budget_grid_factors:
                e = ex(base_budget[m] * f_, 0)["scores"]
                rows.append({"id": sid, "method": m, "factor": f_, "budget": base_budget[m] * f_,
                             "ref_budget": base_budget[m] * cfg.budget_ref_factor, "n_units": d,
                             **pairwise_agreement(e, ref, k)})
        _append_jsonl(out_path, rows)
    return _dedup(read_jsonl(out_path))


def select_budget(df: pd.DataFrame, min_gain: float = 0.02) -> Tuple[Dict[str, int], pd.DataFrame]:
    """[Q3] Pravidlo klesajúcich prínosov (technické stopping rule stanovené vopred – NIE vedecký prah
    „dostatočnej stability“). Pre každú metódu a nastavenie (dataset × model): medián Spearmanovho ρ
    s referenciou pre každý kandidátsky rozpočet; vyberie sa NAJNIŽŠÍ rozpočet, pri ktorom zvýšenie
    na nasledujúci kandidát zlepší medián o menej ako min_gain. Ak k tomu nedôjde, vyberie sa najvyšší
    kandidát (a v DP sa to uvedie). Výsledný faktor pre metódu = maximum cez nastavenia (jeden
    rozpočet pre všetky modely aj datasety – inak by porovnanie medzi nimi miešalo vplyv rozpočtu).
    df musí mať stĺpce dataset, model (pridajú sa v notebooku)."""
    rows, chosen = [], {}
    for (m, ds, mdl), g in df.groupby(["method", "dataset", "model"]):
        med = g.groupby("factor").spearman.median().sort_index()
        facs = med.index.tolist(); pick, reached = facs[-1], False
        for a, b in zip(facs[:-1], facs[1:]):
            if med[b] - med[a] < min_gain:
                pick, reached = a, True; break
        for f_ in facs:
            gi = g[g.factor == f_]
            rows.append({"method": m, "dataset": ds, "model": mdl, "factor": f_, "budget": int(gi.budget.iloc[0]),
                         "median_spearman": med[f_], "median_jaccard@k": gi["jaccard@k"].median(), "n": gi.spearman.notna().sum(),
                         "selected_here": f_ == pick, "rule_reached": reached})
        chosen[m] = max(chosen.get(m, pick), pick)
    tab = pd.DataFrame(rows)
    tab["final_factor"] = tab.method.map(chosen)
    return chosen, tab.round(4)


def ig_steps_pilot(cfg: Config, model, tokenizer, preds: pd.DataFrame, ids: Sequence, out_path: str,
                   log: Callable = print) -> pd.DataFrame:
    """[Q1, Q3] IG na VALIDATION pri pevných n_steps z cfg.ig_steps_grid (BEZ eskalácie), hlavná baseline
    cfg.ig_baseline. Pre každý text a n_steps: completeness delta, splnenie tolerancie, f(x), f(x')
    = p(c* | baseline) – zároveň kontrola výstupu all-<mask> vstupu [Q1]. Pokračuje po odpojení."""
    prev = _dedup(read_jsonl(out_path))
    n_exp = len(cfg.ig_steps_grid)
    done = set(prev.groupby("id").size().loc[lambda v: v >= n_exp].index) if len(prev) else set()
    P = preds.set_index("id")
    todo = [i for i in ids if i not in done]
    log(f"IG n_steps pilot {cfg.dataset}/{cfg.model}: hotových {len(done)}, zostáva {len(todo)}")
    for sid in todo:
        r = P.loc[sid]; text, target = r.text, int(r.pred)
        n_tok = len(tokenizer(text, truncation=True, max_length=cfg.max_length)["input_ids"])
        rows = []
        for st in cfg.ig_steps_grid:
            e = explain_ig(model, tokenizer, text, target, cfg.max_length, st, (), cfg.ig_completeness_tol, cfg.ig_baseline)
            mt = e["meta"]
            rows.append({"id": sid, "label": int(r.label), "pred": target, "outcome": r.outcome, "n_units": len(e["spans"]),
                         "n_tokens": n_tok, "n_steps": st, "delta": mt["completeness_delta"], "ok": mt["completeness_ok"],
                         "f_x": mt["f_x"], "f_baseline": mt["f_baseline"],
                         "p1_baseline": mt["f_baseline"] if target == 1 else 1 - mt["f_baseline"],
                         "unassigned_share": mt["unassigned_share"]})
        _append_jsonl(out_path, rows)
    return _dedup(read_jsonl(out_path))


def select_ig_steps(df: pd.DataFrame, min_ok_share: float = 0.95) -> Tuple[int, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """[Q3] Najmenší n_steps, pri ktorom aspoň min_ok_share textov spĺňa toleranciu completeness –
    v KAŽDOM nastavení (dataset × model); jeden n_steps pre všetky. Ak ho nedosiahne žiadny n_steps
    z mriežky, vyberie sa najväčší a v tabuľke je rule_reached = False.
    Zvyšné texty (≤ 5 %) sa NEignorujú: tabuľka failures rozdelí zlyhania podľa nastavenia, triedy,
    dĺžky a veľkosti |f(x) − f(x')| – systematický problém by sa ukázal ako koncentrácia v jednej
    skupine. Vracia (n_steps, tabuľka podielov, tabuľka zlyhaní podľa skupín, zoznam zlyhaní)."""
    share = df.groupby(["dataset", "model", "n_steps"]).ok.mean().rename("ok_share").reset_index()
    per_setting = {}
    for (ds, mdl), g in share.groupby(["dataset", "model"]):
        okg = g[g.ok_share >= min_ok_share].n_steps
        per_setting[(ds, mdl)] = int(okg.min()) if len(okg) else None
    reached = all(v is not None for v in per_setting.values())
    chosen = max(v for v in per_setting.values() if v is not None) if any(v is not None for v in per_setting.values()) \
        else int(df.n_steps.max())
    if not reached:
        chosen = int(df.n_steps.max())
    share["selected"] = share.n_steps == chosen
    share["rule_reached"] = reached
    at = df[df.n_steps == chosen].copy()
    at["dĺžka"] = at.n_units.map(length_bucket)
    at["abs_fx_minus_fb"] = (at.f_x - at.f_baseline).abs()
    fail_groups = at.groupby(["dataset", "model", "label", "dĺžka"]).agg(
        n=("ok", "size"), n_fail=("ok", lambda v: int((~v.astype(bool)).sum()))).reset_index()
    fail_groups["share_fail"] = fail_groups.n_fail / fail_groups.n
    fails = at[~at.ok.astype(bool)].sort_values("delta", ascending=False)
    return chosen, share.round(4), fail_groups.round(4), fails


def ig_baseline_check(df: pd.DataFrame) -> pd.DataFrame:
    """[Q1] Výstup modelu na all-<mask> vstupe (z ig_steps_pilot, validation): rozdelenie p(toxické | x')
    a podiel extrémnych hodnôt (< 0,1 alebo > 0,9). Nič sa nevyberá ani nemení – ak je výstup extrémny,
    uvedie sa to pri interpretácii IG (vysvetľuje sa rozdiel voči takejto referencii)."""
    t = df.drop_duplicates(["dataset", "model", "id"])
    return t.groupby(["dataset", "model"]).agg(
        n=("p1_baseline", "size"), mean_p1_baseline=("p1_baseline", "mean"), sd=("p1_baseline", "std"),
        min=("p1_baseline", "min"), max=("p1_baseline", "max"),
        share_extreme=("p1_baseline", lambda v: float(((v < 0.1) | (v > 0.9)).mean())),
        share_baseline_pred_toxic=("p1_baseline", lambda v: float((v > 0.5).mean()))).reset_index().round(4)


def xai_overrides_from_pilot(cfg: Config, budget_factors: Dict[str, int], ig_steps: int) -> dict:
    """[T1] Nastavenia XAI odvodené z pilotu v2 (iba validation). Eskalácia IG = väčšie hodnoty mriežky
    (pre ≤ 5 % textov mimo tolerancie); citlivosť IG na n_steps = najväčšia hodnota mriežky (príp. 2×)."""
    larger = [s for s in cfg.ig_steps_grid if s > ig_steps]
    return {"lime_num_samples": int(cfg.lime_num_samples * budget_factors.get("lime", 1)),
            "shap_max_evals": int(cfg.shap_max_evals * budget_factors.get("shap", 1)),
            "ig_n_steps": int(ig_steps),
            "ig_steps_escalation": [int(s) for s in larger],
            "ig_steps_check": int(max(cfg.ig_steps_grid)) if larger else int(2 * ig_steps)}


def _ci95(x) -> Tuple[float, float]:
    x = np.asarray(pd.Series(x).dropna(), float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(0)
    bs = [rng.choice(x, len(x)).mean() for _ in range(1000)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _mean_ci(df: pd.DataFrame, by, cols) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by if isinstance(by, list) else [by], key)); row["n"] = len(g)
        for c in cols:
            if c in g:
                lo, hi = _ci95(g[c]); row[c] = g[c].mean(); row[f"{c}_ci"] = f"[{lo:.3f}; {hi:.3f}]"
        rows.append(row)
    return pd.DataFrame(rows)


FAITH_MAIN = ["comp_gain", "suff_gain", "naopc", "mask_comp_gain", "mask_suff_gain", "comp_aopc", "suff_aopc",
              "gini", "eff_units_rel", "sec"]


def length_bucket(n: int) -> str:
    return "< 5" if n < 5 else ("5–15" if n <= 15 else "> 15")


def _holm(pvals: Sequence[float]) -> List[float]:
    """Holmova korekcia (step-down); NaN sa berie ako 1."""
    p = [1.0 if (v is None or not np.isfinite(v)) else float(v) for v in pvals]
    order = sorted(range(len(p)), key=lambda i: p[i])
    m = len(p); adj = [1.0] * m; running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i])); adj[i] = running
    return adj


def _rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """Veľkosť efektu k Wilcoxonovmu testu pre párové dáta (matched-pairs rank-biserial r ∈ [−1, 1];
    Kerby, 2014): r = (R+ − R−) / (R+ + R−), nulové rozdiely sa vynechajú. r > 0 => x > y."""
    from scipy.stats import rankdata
    dlt = np.asarray(x, float) - np.asarray(y, float)
    dlt = dlt[dlt != 0]
    if len(dlt) == 0:
        return 0.0
    rk = rankdata(np.abs(dlt))
    return float((rk[dlt > 0].sum() - rk[dlt < 0].sum()) / rk.sum())


def method_agreement(expl: pd.DataFrame, k_frac: float = 0.20) -> pd.DataFrame:
    """Zhoda medzi metódami na tom istom texte a modeli (disagreement problem; Krishna et al., 2022).
    Nepotrebuje ďalšie volania modelu – počíta sa z uložených vysvetlení. Nie je to metrika kvality
    (zhoda ≠ vernosť), ale kontext k RQ2 a podklad na výber problematických prípadov (RQ4)."""
    from itertools import combinations
    rows = []
    for sid, g in expl.groupby("id"):
        E = {r.method: np.asarray(r.scores, float) for r in g.itertuples()}
        for a, b in combinations(sorted(E), 2):
            k = max(1, math.ceil(k_frac * len(E[a])))
            rows.append({"id": sid, "pair": f"{a}–{b}", **pairwise_agreement(E[a], E[b], k)})
    return pd.DataFrame(rows)


def cross_seed_flag(cs: pd.DataFrame) -> pd.DataFrame:
    """[P3] Pridá stĺpec all_seeds_agree: True, ak modely zo VŠETKÝCH ostatných seedov predikujú pre
    text tú istú triedu ako hlavný seed (t. j. seedy 42/43/44 sa zhodujú)."""
    cs = cs.copy()
    agree = cs.drop_duplicates(["id", "other_seed"]).groupby("id").pred_agree.all()
    cs["all_seeds_agree"] = cs.id.map(agree).astype(bool)
    return cs


def cross_seed_summary(cs: pd.DataFrame) -> pd.DataFrame:
    """[P3, T6] Osobitná evidencia textov, pri ktorých sa medzi seedmi zmení samotná predikcia:
    počet a podiel textov, rozdelenie zmien podľa výsledku hlavného seedu (TP/TN/FP/FN) a – iba
    OPISNE – zhoda vysvetlení na týchto textoch (nie je to miera nestability XAI, lebo druhý model
    predikuje inú triedu)."""
    cs = cs if "all_seeds_agree" in cs else cross_seed_flag(cs)
    per_text = cs.drop_duplicates("id")
    ch = per_text[~per_text.all_seeds_agree]
    rows = [{"skupina": "všetky texty", "n_texts": len(per_text), "share": 1.0},
            {"skupina": "seedy sa zhodujú (primárna analýza)", "n_texts": int(per_text.all_seeds_agree.sum()),
             "share": float(per_text.all_seeds_agree.mean()) if len(per_text) else np.nan},
            {"skupina": "predikcia sa medzi seedmi mení", "n_texts": len(ch),
             "share": len(ch) / max(1, len(per_text)),
             "zmeny_podla_vysledku": str(ch.outcome.value_counts().to_dict()) if "outcome" in ch else ""}]
    chg = cs[~cs.all_seeds_agree]
    for m, g in chg.groupby("method"):
        rows.append({"skupina": f"opisne – zhoda vysvetlení pri zmene predikcie ({m})", "n_texts": g.id.nunique(),
                     "spearman": g.spearman.mean(), "jaccard@k": g["jaccard@k"].mean()})
    return pd.DataFrame(rows).round(4)


def summarize_xai(res: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Súhrny pre DP: priemer + 95 % bootstrap CI.
      faithfulness (+ podľa výsledku TP/TN/FP/FN a dĺžky), ig_diagnostics,
      repeatability / sensitivity – [B8] ODDELENÉ tabuľky; sensitivity sa nečíta ako rebríček metód;
                    repeatability iba LIME a SHAP [P2],
      model_flip_rate – [B11] flip rate modelu po perturbácii (vlastnosť MODELU, nie metódy XAI),
      robustness – zhoda vysvetlení iba na textoch, kde sa trieda nezmenila,
      robustness_vs_repeatability – robustnosť proti „dnu šumu“ opakovateľnosti (dôležité pre LIME),
      cross_seed – [P3] iba texty, kde sa všetky 3 seedy zhodujú v predikcii,
      cross_seed_pred_change – [P3, T6] evidencia textov so zmenou predikcie medzi seedmi,
      method_agreement."""
    out = {}
    f = res.get("faithfulness", pd.DataFrame())
    if len(f):
        f = f.copy(); f["dĺžka"] = f.n_units.map(length_bucket)
        out["faithfulness"] = _mean_ci(f, "method", FAITH_MAIN).round(4)
        out["faithfulness_by_outcome"] = f.pivot_table(index="outcome", columns="method", values="comp_gain", aggfunc="mean").round(4)
        # [Q1] all-<mask> vstup je pre oba modely silne netoxický -> IG pri predikcii „netoxické“ rozdeľuje
        # iba malý rozdiel f(x) − f(x'); vernosť sa preto reportuje aj zvlášť podľa predikovanej triedy c*
        fp = f.assign(predikovana_trieda=f.pred.map({0: "netoxická", 1: "toxická"}))
        out["faithfulness_by_pred"] = fp.pivot_table(index=["predikovana_trieda", "method"], values=["naopc", "comp_gain", "suff_gain"],
                                                     aggfunc="mean").round(4).reset_index()
        out["faithfulness_by_length"] = f.pivot_table(index="dĺžka", columns="method", values="comp_gain", aggfunc=["mean", "count"]).round(4)
        if "meta_f_baseline" in f:
            ig = f[f.method == "ig"]
            out["ig_diagnostics"] = pd.DataFrame({
                "baseline": [ig.meta_baseline.iloc[0] if len(ig) else None],
                "completeness_ok": [ig.meta_completeness_ok.mean()],
                "steps": [ig.meta_n_steps.value_counts().to_dict()],
                "f_baseline_mean": [ig.meta_f_baseline.mean()],
                "f_x_minus_f_baseline_mean": [(ig.meta_f_x - ig.meta_f_baseline).mean()],
                "unassigned_share_mean": [ig.meta_unassigned_share.mean() if "meta_unassigned_share" in ig else np.nan],
                "naopc_computed_share": [f.naopc.notna().mean()]})
        if "meta_surrogate_r2" in f:
            out["lime_r2_median"] = pd.DataFrame({"median_r2": [f[f.method == "lime"].meta_surrogate_r2.median()]})
    agree_cols = ["spearman", "jaccard@k", "rank_agreement@k", "l2_change"]
    s = res.get("stability", pd.DataFrame())
    if len(s) and "kind" in s:
        rep = s[s.kind == "repeatability"]
        out["repeatability"] = _mean_ci(rep, ["method", "variant"], agree_cols + ["rel_sd"]).round(4)
        out["sensitivity"] = _mean_ci(s[s.kind == "sensitivity"], ["method", "variant"], agree_cols).round(4)
    rb = res.get("robustness", pd.DataFrame())
    if len(rb):
        per_text = rb.drop_duplicates(["id", "perturbation"])
        out["model_flip_rate"] = per_text.groupby("perturbation").agg(
            n=("pred_flip", "size"), flip_rate=("pred_flip", "mean"), delta_p_mean=("delta_p", "mean")).reset_index().round(4)
        keep = rb[~rb.pred_flip]
        out["robustness"] = _mean_ci(keep, ["method", "perturbation"], agree_cols).round(4)
        if len(s) and "kind" in s:
            rr = keep.groupby("method")[["spearman", "l2_change"]].mean().add_prefix("robust_")
            pp = s[s.kind == "repeatability"].groupby("method")[["spearman", "l2_change"]].mean().add_prefix("repeat_")
            t = rr.join(pp)
            # [P2] IG sa neopakuje (deterministický): jeho „dno šumu“ je 0 z definície algoritmu, nie
            # nameraná hodnota – vyznačené v stĺpci repeat_source, nečítať ako lepšiu opakovateľnosť
            t["repeat_source"] = np.where(t.repeat_spearman.notna(), "namerané", "deterministická (z definície)")
            t.loc[t.repeat_spearman.isna(), ["repeat_spearman", "repeat_l2_change"]] = [1.0, 0.0]
            t["excess_spearman_drop"] = t.repeat_spearman - t.robust_spearman   # pokles NAD šumom vysvetľovača
            out["robustness_vs_repeatability"] = t.reset_index().round(4)
    cs = res.get("cross_seed", pd.DataFrame())
    if len(cs):
        cs = cross_seed_flag(cs)
        # [P3] primárne iba texty, kde všetky 3 seedy predikujú tú istú triedu
        out["cross_seed"] = _mean_ci(cs[cs.all_seeds_agree], "method", agree_cols).round(4)
        out["cross_seed_pred_change"] = cross_seed_summary(cs)
    ex = res.get("explanations", pd.DataFrame())
    if len(ex):
        out["method_agreement"] = _mean_ci(method_agreement(ex), "pair", ["spearman", "jaccard@k"]).round(4)
    return out


def compare_models_xai(res_a: Dict[str, pd.DataFrame], res_b: Dict[str, pd.DataFrame], metric: str = "naopc",
                       table: str = "faithfulness") -> pd.DataFrame:
    """RQ3: párové porovnanie dvoch modelov pre každú metódu na SPOLOČNÝCH textoch (Wilcoxon,
    Holmova korekcia cez metódy, veľkosť efektu rank-biserial r).
    Na porovnanie modelov používať NAOPC – surové AOPC nie sú medzi modelmi porovnateľné (Edin et al., 2025).
    Pozn.: rozdiel IG medzi modelmi je interpretovateľný iba preto, že obe používajú tú istú baseline [B10]."""
    from scipy.stats import wilcoxon
    a, b = res_a[table], res_b[table]
    rows = []
    for m in sorted(set(a.method) & set(b.method)):
        x = a[a.method == m].set_index("id")[metric]; y = b[b.method == m].set_index("id")[metric]
        j = pd.concat([x, y], axis=1, keys=["a", "b"]).dropna()
        p = float(wilcoxon(j.a, j.b).pvalue) if len(j) >= 5 and (j.a != j.b).any() else float("nan")
        rows.append({"method": m, "n": len(j), "mean_a": j.a.mean(), "mean_b": j.b.mean(), "diff": (j.a - j.b).mean(),
                     "median_diff": (j.a - j.b).median(), "rank_biserial_r": _rank_biserial(j.a, j.b), "wilcoxon_p": p})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = _holm(out.wilcoxon_p.tolist())
    return out.round(4)


def compare_models_robustness(res_a: Dict[str, pd.DataFrame], res_b: Dict[str, pd.DataFrame],
                              metric: str = "spearman") -> pd.DataFrame:
    """[B11] RQ3 pre robustnosť: podmienenie „trieda sa nezmenila“ vyberá pre každý model INÚ
    podmnožinu textov. Na porovnanie modelov sa preto použije iba PRIENIK – dvojice (text, perturbácia),
    kde sa nepreklopil ani jeden model. Počet vylúčených dvojíc sa reportuje."""
    from scipy.stats import wilcoxon
    a, b = res_a["robustness"], res_b["robustness"]
    key = ["id", "perturbation", "method"]
    j = a[key + ["pred_flip", metric]].merge(b[key + ["pred_flip", metric]], on=key, suffixes=("_a", "_b"))
    n_all = j.drop_duplicates(["id", "perturbation"]).shape[0]
    j = j[~j.pred_flip_a & ~j.pred_flip_b].dropna(subset=[f"{metric}_a", f"{metric}_b"])
    rows = []
    for m, g in j.groupby("method"):
        p = float(wilcoxon(g[f"{metric}_a"], g[f"{metric}_b"]).pvalue) if len(g) >= 5 and (g[f"{metric}_a"] != g[f"{metric}_b"]).any() else float("nan")
        rows.append({"method": m, "n_pairs_intersection": len(g), "n_pairs_all": n_all,
                     "mean_a": g[f"{metric}_a"].mean(), "mean_b": g[f"{metric}_b"].mean(),
                     "rank_biserial_r": _rank_biserial(g[f"{metric}_a"], g[f"{metric}_b"]), "wilcoxon_p": p})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = _holm(out.wilcoxon_p.tolist())
    return out.round(4)


def compare_models_cross_seed(res_a: Dict[str, pd.DataFrame], res_b: Dict[str, pd.DataFrame],
                              metric: str = "spearman") -> pd.DataFrame:
    """[P3] RQ3 pre stabilitu naprieč seedmi: iba PRIENIK textov, kde sa VŠETKY 3 seedy zhodujú
    v predikcii pri OBOCH modeloch (rovnaké pravidlo ako prienik pri robustnosti [B11]). Pre každý
    text sa zhoda spriemeruje cez dvojice (hlavný seed, iný seed). Počty textov sa reportujú."""
    def per_text(res):
        cs = cross_seed_flag(res["cross_seed"])
        return cs[cs.all_seeds_agree].groupby(["id", "method"], as_index=False)[metric].mean()
    a, b = per_text(res_a), per_text(res_b)
    n_all = res_a["cross_seed"].id.nunique()
    out = compare_models_xai({"cs": a}, {"cs": b}, metric, table="cs")
    if len(out):
        out.insert(1, "n_texts_all", n_all)
    return out


# ---- RQ1: štatistika klasifikácie ----

def mcnemar_exact(y, pa, pb) -> Dict[str, float]:
    """Exaktný McNemarov test na tých istých testovacích textoch: b = správne iba model A, c = iba model B."""
    from scipy.stats import binomtest
    y, pa, pb = map(np.asarray, (y, pa, pb))
    b = int(((pa == y) & (pb != y)).sum()); c = int(((pa != y) & (pb == y)).sum())
    p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    return {"only_a_correct": b, "only_b_correct": c, "p": p}


def paired_bootstrap_f1_diff(y, pa, pb, n: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Rozdiel macro-F1 (A − B) s 95 % intervalom z párového bootstrapu (rovnaké prevzorkovanie pre oba)."""
    from sklearn.metrics import f1_score
    y, pa, pb = map(np.asarray, (y, pa, pb))
    rng = np.random.default_rng(seed); diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append(f1_score(y[i], pa[i], average="macro") - f1_score(y[i], pb[i], average="macro"))
    d0 = f1_score(y, pa, average="macro") - f1_score(y, pb, average="macro")
    return {"diff": float(d0), "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5)),
            "share_diff_le_0": float(np.mean(np.array(diffs) <= 0))}


def compare_classifiers(preds_a: pd.DataFrame, preds_b: pd.DataFrame) -> Dict[str, float]:
    j = preds_a[["id", "label", "pred"]].merge(preds_b[["id", "pred"]], on="id", suffixes=("_a", "_b"))
    return {**mcnemar_exact(j.label, j.pred_a, j.pred_b), **paired_bootstrap_f1_diff(j.label, j.pred_a, j.pred_b), "n": len(j)}


def pooled_seed_bootstrap_f1_diff(preds_a: Dict[int, pd.DataFrame], preds_b: Dict[int, pd.DataFrame],
                                  n: int = 2000, seed: int = 0) -> Dict[str, float]:
    """[P1] Súhrnná veľkosť rozdielu macro-F1 (A − B) cez všetky seedy: rozdiel sa spriemeruje cez
    seedy a interval sa odhadne párovým bootstrapom testovacích TEXTOV (v každej replikácii rovnaké
    prevzorkovanie pre oba modely aj všetky seedy). Interval teda vyjadruje neistotu zo vzorky
    testovacích textov pri priemere cez seedy; NIE je to inferencia o variabilite tréningu (na to
    3 seedy nestačia) – tá sa iba opisuje (min–max rozdielu cez seedy)."""
    seeds = sorted(set(preds_a) & set(preds_b))
    base = preds_a[seeds[0]][["id", "label"]].sort_values("id").reset_index(drop=True)
    y = base.label.to_numpy()
    PA, PB = [], []
    for s in seeds:
        for P, store in ((preds_a[s], PA), (preds_b[s], PB)):
            q = P.set_index("id").loc[base.id]
            assert (q.label.to_numpy() == y).all(), "seedy/modely nemajú rovnaké testovacie texty"
            store.append(q.pred.to_numpy())

    def mf1(yt, yp):   # binárne macro-F1 cez numpy (rýchlejšie ako sklearn v 2000 replikáciách)
        out = []
        for c in (0, 1):
            tp = np.sum((yp == c) & (yt == c)); fp = np.sum((yp == c) & (yt != c)); fn = np.sum((yp != c) & (yt == c))
            out.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
        return float(np.mean(out))

    def mean_diff(idx):
        return float(np.mean([mf1(y[idx], pa[idx]) - mf1(y[idx], pb[idx]) for pa, pb in zip(PA, PB)]))
    all_idx = np.arange(len(y))
    d0 = mean_diff(all_idx)
    rng = np.random.default_rng(seed)
    bs = [mean_diff(rng.integers(0, len(y), len(y))) for _ in range(n)]
    return {"n_seeds": len(seeds), "pooled_diff": d0, "pooled_ci_low": float(np.percentile(bs, 2.5)),
            "pooled_ci_high": float(np.percentile(bs, 97.5)), "n_test": len(y)}


def rq1_summary(per_seed: pd.DataFrame, pooled: pd.DataFrame) -> pd.DataFrame:
    """[P1] Záver RQ1 pre každý dataset. Rozhoduje (1) KONZISTENTNOSŤ smeru rozdielu cez seedy
    a (2) SÚHRNNÁ veľkosť rozdielu (priemer cez seedy + pooled bootstrap CI). Intervaly a McNemar
    pre jednotlivé seedy sa reportujú, ale NIE sú podmienkou záveru (nepožaduje sa, aby CI
    neobsahoval nulu v každom seede). per_seed = výstup compare_classifiers pre každý seed
    (stĺpce dataset, seed, diff, ci_low, ci_high, p); pooled = pooled_seed_bootstrap_f1_diff."""
    rows = []
    for ds, g in per_seed.groupby("dataset"):
        n_pos, n_neg = int((g["diff"] > 0).sum()), int((g["diff"] < 0).sum())
        pr = pooled[pooled.dataset == ds].iloc[0]
        consistent = n_pos == len(g) or n_neg == len(g)
        ci_excl0 = pr.pooled_ci_low > 0 or pr.pooled_ci_high < 0
        if n_pos == 0 and n_neg == 0:
            verdict = "nulový rozdiel vo všetkých seedoch"
        elif consistent and ci_excl0:
            verdict = "konzistentný smer vo všetkých seedoch a súhrnný interval bez nuly"
        elif consistent:
            verdict = "konzistentný smer, ale súhrnný interval obsahuje nulu – formulovať opatrne"
        else:
            verdict = "smer nie je rovnaký vo všetkých seedoch – rozdiel modelov nie je konzistentný"
        rows.append({"dataset": ds, "n_seeds": len(g), "seeds_A_better": n_pos, "seeds_B_better": n_neg,
                     "diff_mean": g["diff"].mean(), "diff_min": g["diff"].min(), "diff_max": g["diff"].max(),
                     "pooled_diff": pr.pooled_diff, "pooled_ci_low": pr.pooled_ci_low, "pooled_ci_high": pr.pooled_ci_high,
                     "seeds_mcnemar_p_lt_0.05": int((g["p"] < 0.05).sum()), "zaver": verdict})
    return pd.DataFrame(rows).round(4)


def aggregate_seeds(results: pd.DataFrame, metrics=("macro_f1", "f1_class0", "f1_class1", "accuracy",
                                                    "roc_auc", "pr_auc", "ece")) -> pd.DataFrame:
    """[B4] Priemer ± SD cez tréningové seedy (42, 43, 44) pre každý dataset × model. S 3 seedmi je
    SD iba hrubý odhad variability – v DP uvádzať aj min–max a hodnoty jednotlivých seedov [P1]."""
    g = results.groupby(["dataset", "model"])
    out = g.size().rename("n_seeds").to_frame()
    for m in metrics:
        if m in results:
            out[f"{m}_mean"] = g[m].mean(); out[f"{m}_sd"] = g[m].std()
            out[f"{m}_min"] = g[m].min(); out[f"{m}_max"] = g[m].max()
    return out.reset_index().round(4)


def friedman_wilcoxon(df: pd.DataFrame, metric: str, block: str = "id", group: str = "method") -> Dict:
    """RQ2: párové porovnanie metód na tých istých textoch – Friedmanov test + post-hoc Wilcoxon
    s Holmovou korekciou (Demšar, 2006). Veľkosti efektu: Kendallovo W pre Friedmana
    (W = χ² / (n · (k − 1))) a rank-biserial r pre každú dvojicu."""
    from itertools import combinations
    from scipy.stats import friedmanchisquare, wilcoxon
    from scipy.stats import rankdata
    wide = df.pivot_table(index=block, columns=group, values=metric).dropna()
    res = {"n_blocks": len(wide)}
    # [P4] priemerné poradie metód (1 = najlepšia; pre všetky používané metriky platí „vyššie = lepšie“:
    # comp_gain, suff_gain, naopc, spearman) – podklad na porovnanie poradia naprieč nastaveniami
    if len(wide):
        ranks = np.apply_along_axis(lambda r: rankdata(-r), 1, wide.to_numpy())
        res["mean_ranks"] = dict(zip(wide.columns, ranks.mean(0).round(3)))
        res["order"] = " > ".join(sorted(res["mean_ranks"], key=res["mean_ranks"].get))
    if wide.shape[1] >= 3 and len(wide) >= 5:
        fr = friedmanchisquare(*[wide[c] for c in wide.columns])
        res["friedman_p"] = float(fr.pvalue)
        res["kendall_w"] = float(fr.statistic / (len(wide) * (wide.shape[1] - 1)))
    pv, rb = [], []
    for a, b in combinations(wide.columns, 2):
        try:
            pv.append((f"{a} vs {b}", float(wilcoxon(wide[a], wide[b]).pvalue)))
        except ValueError:
            pv.append((f"{a} vs {b}", float("nan")))
        rb.append(_rank_biserial(wide[a], wide[b]))
    adj = _holm([p for _, p in pv])
    res["wilcoxon_holm"] = {pv[i][0]: {"p": pv[i][1], "p_holm": adj[i], "rank_biserial_r": rb[i]} for i in range(len(pv))}
    return res


def rq3_consistency(rq2: pd.DataFrame, settings_cols=("dataset", "model")) -> pd.DataFrame:
    """[P4] RQ3: Do akej miery sú zistenia o RELATÍVNEJ kvalite XAI metód konzistentné naprieč
    modelmi a dvoma aplikačnými nastaveniami (datasetmi)? Každé nastavenie (dataset × model) sa
    vyhodnotí ZVLÁŠŤ (rq2: Friedman/Wilcoxon na tých istých textoch) a tu sa iba POROVNAJÚ:
      * poradie metód podľa priemerného poradia (order) v každom nastavení,
      * či je rovnaká najlepšia metóda a rovnaké celé poradie všade,
      * Kendallovo W zhody poradí naprieč nastaveniami (opisne; pri 3 metódach a 4 nastaveniach hrubé),
      * rozsah veľkostí efektu (rank-biserial r) každej dvojice metód naprieč nastaveniami.
    ŽIADNY inferenčný test medzi datasetmi: ToxicSK a hate_speech_slovak majú iné texty, anotáciu,
    distribúciu tried a čiastočne inú úlohu – rozdiel nie je čistý „efekt datasetu“ a párový test
    nie je možný (nie sú to tie isté texty)."""
    rows = []
    rank_cols = [c for c in rq2.columns if c.startswith("rank_")]
    r_cols = [c for c in rq2.columns if c.endswith("_r") and " vs " in c]
    for (tab, met), g in rq2.groupby(["table", "metric"]):
        g = g.dropna(subset=["order"])
        if not len(g):
            continue
        R = g[rank_cols].dropna(axis=1, how="all")
        row = {"table": tab, "metric": met, "n_settings": len(g),
               "orders": " | ".join(f"{'/'.join(str(g.loc[i, c]) for c in settings_cols)}: {g.loc[i, 'order']}" for i in g.index),
               "same_best_everywhere": g["order"].str.split(" > ").str[0].nunique() == 1,
               "same_order_everywhere": g["order"].nunique() == 1}
        if R.shape[0] >= 2 and R.shape[1] >= 2 and not R.isna().any().any():
            from scipy.stats import rankdata
            rr = np.vstack([rankdata(v) for v in R.to_numpy()])      # poradia metód v každom nastavení
            m_, n_ = rr.shape                                           # m nastavení, n metód
            S = ((rr.sum(0) - m_ * (n_ + 1) / 2) ** 2).sum()
            row["kendall_w_across_settings"] = float(12 * S / (m_ ** 2 * (n_ ** 3 - n_)))
        for c in r_cols:
            v = g[c].dropna()
            if len(v):
                row[f"{c[:-2]} r_min"] = v.min(); row[f"{c[:-2]} r_max"] = v.max()
                row[f"{c[:-2]} same_sign"] = bool((v > 0).all() or (v < 0).all())
        rows.append(row)
    return pd.DataFrame(rows).round(3)


# ----------------------------------------------------------------------------------------------
# 8. userNNNN ako možný datasetový artefakt / shortcut [B12]
# ----------------------------------------------------------------------------------------------
# Postup v troch krokoch, ktoré sa navzájom overujú:
#   (a) asociácia s triedou v DÁTACH (train) – môže sa model userNNNN naučiť ako shortcut?
#       (shortcut learning; Geirhos et al., 2020)
#   (b) kontrafaktuál na MODELI – mení sa predikcia, keď zmienky štandardizujem na `user` [P5] /
#       odstránim / prečíslujem? Štandardizácia oddelí efekt PRÍTOMNOSTI zmienky od efektu
#       KONKRÉTNEHO identifikátora.
#       Toto je „pravda“ o závislosti modelu, nezávislá od XAI.
#   (c) XAI – označujú metódy userNNNN ako dôležité, a SÚHLASÍ to s (b)? Ak model na userNNNN
#       závisí (b), vernú metódu poznáme podľa toho, že ho zvýrazní; ak nezávisí, zvýraznenie je
#       falošný poplach. Adebayo et al. (2022) ukázali, že atribučné metódy môžu spurióznu
#       závislosť prehliadnuť aj falošne indikovať – tento test je preto validáciou XAI so známou
#       odpoveďou, nie iba popisom dát.

def user_token_association(split_df: pd.DataFrame, part: Sequence[str] = ("train", "validation")) -> pd.DataFrame:
    """(a) Kontingenčná tabuľka výskyt userNNNN × label, podiel triedy 1, odds ratio a Fisherov test."""
    from scipy.stats import fisher_exact
    d = split_df[split_df.split.isin(part)].copy()
    d["has_user"] = d.text.str.contains(USER_RE)
    d["n_user"] = d.text.map(lambda t: len(USER_RE.findall(t)))
    ct = pd.crosstab(d.has_user, d.label)
    ct = ct.reindex(index=[False, True], columns=[0, 1], fill_value=0)
    odds, p = fisher_exact(ct.values)
    out = pd.DataFrame({"has_user": [False, True], "n": ct.sum(1).values,
                        "share_label1": (ct[1] / ct.sum(1).replace(0, np.nan)).values})
    out.attrs.update({"odds_ratio": float(odds), "fisher_p": float(p),
                      "share_texts_with_user": float(d.has_user.mean()),
                      "mean_mentions_if_present": float(d.loc[d.has_user, "n_user"].mean()) if d.has_user.any() else 0.0})
    return out


def _renumber_users(text: str, rng: np.random.Generator) -> str:
    return USER_RE.sub(lambda m: f"user{rng.integers(1000, 9999)}", text)


def _remove_users(text: str) -> str:
    t = USER_RE.sub("", text)
    return re.sub(r"\s{2,}", " ", t).strip()


USER_STANDARD_TOKEN = "user"   # [P5] jeden neutrálny token pre všetky zmienky


def _standardize_users(text: str) -> str:
    """[P5] Všetky zmienky userNNNN -> jeden rovnaký token `user` (zmienka ostane, identifikátor zmizne)."""
    return USER_RE.sub(USER_STANDARD_TOKEN, text)


def user_token_counterfactual(predictor: "Predictor", preds: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """(b) Pre testovacie texty so zmienkou userNNNN: p(c*) a flip po zásahu do textu
       'standardize' – [P5] všetky zmienky -> jeden token `user` (zmizne KONKRÉTNY identifikátor),
       'remove'      – odstránenie všetkých zmienok (zmizne aj samotná PRÍTOMNOSŤ zmienky),
       'renumber'    – nahradenie inými náhodnými číslami (iný konkrétny identifikátor).
    c* = pôvodná predikcia. delta_p = p(c* | originál) − p(c* | zásah); kladné = pokles podpory c*.
    Rozklad (user_token_effects): efekt identifikátora = originál vs. standardize,
    efekt prítomnosti zmienky = standardize vs. remove; ich súčet = celkový efekt remove."""
    rows = []
    sub = preds[preds.text.str.contains(USER_RE)]
    for r in sub.itertuples():
        rng = np.random.default_rng(_id_seed(seed, r.id, "renumber"))
        c = int(r.pred)
        p0 = predictor([r.text])[0]
        for kind, t2 in [("standardize", _standardize_users(r.text)), ("remove", _remove_users(r.text)),
                         ("renumber", _renumber_users(r.text, rng))]:
            p2 = predictor([t2])[0]
            rows.append({"id": r.id, "label": r.label, "pred": c, "kind": kind, "p_orig": float(p0[c]),
                         "p_after": float(p2[c]), "delta_p": float(p0[c] - p2[c]), "flip": int(p2.argmax()) != c})
    return pd.DataFrame(rows)


def user_token_effects(cf: pd.DataFrame) -> pd.DataFrame:
    """[P5] Rozklad efektu zmienok na úrovni textu a súhrn:
       identifier_effect = p(c*|originál) − p(c*|standardize)   (konkrétne číslo / ID),
       presence_effect   = p(c*|standardize) − p(c*|remove)     (prítomnosť zmienky ako takej),
       total_effect      = p(c*|originál) − p(c*|remove)       (= súčet oboch),
       renumber_effect   = p(c*|originál) − p(c*|renumber)     (iné ID – kontrola memorovania).
    Súhrn: priemer, medián a podiel textov s |efektom| > 0,05; flip rate pre každý zásah."""
    w = cf.pivot_table(index="id", columns="kind", values="p_after")
    p0 = cf.groupby("id").p_orig.first()
    per = pd.DataFrame({"identifier_effect": p0 - w["standardize"], "presence_effect": w["standardize"] - w["remove"],
                        "total_effect": p0 - w["remove"], "renumber_effect": p0 - w["renumber"]})
    rows = []
    for c in per.columns:
        v = per[c].dropna()
        rows.append({"efekt": c, "n": len(v), "mean": v.mean(), "median": v.median(),
                     "share_abs_gt_0.05": float((v.abs() > 0.05).mean()) if len(v) else np.nan})
    summ = pd.DataFrame(rows)
    fl = cf.groupby("kind").flip.mean()
    summ["flip_rate_zasahu"] = summ.efekt.map({"identifier_effect": fl.get("standardize"), "total_effect": fl.get("remove"),
                                               "renumber_effect": fl.get("renumber")})
    return summ.round(4), per.reset_index()


def user_token_tokenization(tokenizers: Dict[str, object], examples=("user", "user1234", "user98765")) -> pd.DataFrame:
    """[P5] Ako tokenizéry delia zmienky – kontrola, že štandardizovaný token `user` je pre oba modely
    krátky a porovnateľný (inak by sa efekt štandardizácie medzi modelmi líšil aj tokenizáciou)."""
    rows = []
    for name, tok in tokenizers.items():
        for ex in examples:
            ids = tok(" " + ex, add_special_tokens=False)["input_ids"]
            rows.append({"model": name, "text": ex, "n_tokens": len(ids), "tokens": tok.convert_ids_to_tokens(ids)})
    return pd.DataFrame(rows)


def user_token_xai(expl: pd.DataFrame, k_frac: float = 0.20) -> pd.DataFrame:
    """(c) Pre každý text so zmienkou a metódu: je userNNNN top-1? je v top-k (k = ceil(0.2 d))?
    podiel |atribúcie| na zmienkach a očakávaný podiel pri náhodnom poradí (n_user / d)."""
    rows = []
    for r in expl.itertuples():
        is_u = np.array([bool(re.fullmatch(r"user\d+", u, re.I)) for u in r.units])
        if not is_u.any():
            continue
        sc = np.asarray(r.scores, float); d = len(sc); k = max(1, math.ceil(k_frac * d))
        order = rank_units(sc)
        rows.append({"id": r.id, "method": r.method, "n_units": d, "n_user": int(is_u.sum()),
                     "top1_is_user": bool(is_u[order[0]]), "user_in_topk": bool(is_u[order[:k]].any()),
                     "user_abs_mass": float(np.abs(sc[is_u]).sum() / (np.abs(sc).sum() or 1.0)),
                     "random_expected_mass": float(is_u.sum() / d), "user_attr_sum": float(sc[is_u].sum())})
    return pd.DataFrame(rows)


def user_token_validation(xai_df: pd.DataFrame, cf_df: pd.DataFrame) -> pd.DataFrame:
    """(b) × (c): Spearmanova korelácia medzi atribúciou zmienok (user_attr_sum) a skutočným
    efektom ich odstránenia (delta_p pre 'remove' = celkový efekt; XAI vysvetľuje originál, kde
    zmienka aj identifikátor sú prítomné naraz) cez texty, pre každú metódu.
    Vysoká kladná korelácia = metóda verne zachytáva závislosť modelu na userNNNN."""
    from scipy.stats import spearmanr
    cf = cf_df[cf_df.kind == "remove"][["id", "delta_p"]]
    rows = []
    for m, g in xai_df.merge(cf, on="id").groupby("method"):
        ok = len(g) >= 5 and g.user_attr_sum.std() > 0 and g.delta_p.std() > 0
        rows.append({"method": m, "n": len(g), "spearman_attr_vs_effect": float(spearmanr(g.user_attr_sum, g.delta_p).statistic) if ok else np.nan,
                     "top1_share": g.top1_is_user.mean(), "topk_share": g.user_in_topk.mean(),
                     "mass_over_random": (g.user_abs_mass / g.random_expected_mass).mean()})
    return pd.DataFrame(rows).round(4)


# ----------------------------------------------------------------------------------------------
# 9. Podklady pre doplnkovú kvalitatívnu analýzu (pôvodná RQ4)
# ----------------------------------------------------------------------------------------------

def failure_cases(res: Dict[str, pd.DataFrame], n_per_group: int = 15, seed: int = 42) -> pd.DataFrame:
    """Vyberie kandidátov na ručnú kvalitatívnu analýzu typických zlyhaní vysvetlení (irónia,
    negácia, kontextová/implicitná toxicita). Výber je objektívny a vopred daný – ručne sa iba
    anotuje typ javu, nie vyberá, čo sa ukáže:
      'chyba modelu'         – FP/FN (vysvetlenie nesprávnej predikcie),
      'nevernosť'            – comp_gain ≤ 0 pri všetkých metódach (žiadna nie je lepšia ako náhoda),
      'nezhoda metód'        – najnižší priemerný Spearman medzi metódami (disagreement).
    Výsledok je CSV so stĺpcom 'jav' na doplnenie ručnej anotácie."""
    f, ex = res["faithfulness"], res["explanations"]
    texts = ex.drop_duplicates("id").set_index("id")[["text", "label", "pred", "outcome"]]
    groups = []
    err = texts[texts.outcome.isin(["FP", "FN"])]
    groups.append(err.sample(min(n_per_group, len(err)), random_state=seed).assign(dovod="chyba modelu"))
    unf = f.groupby("id").comp_gain.max()
    unf = texts.loc[unf[unf <= 0].index]
    groups.append(unf.sample(min(n_per_group, len(unf)), random_state=seed).assign(dovod="nevernosť"))
    ag = method_agreement(ex).groupby("id").spearman.mean().sort_values()
    groups.append(texts.loc[ag.index[:n_per_group]].assign(dovod="nezhoda metód"))
    out = pd.concat(groups).reset_index()
    out["jav"] = ""   # ručná anotácia: irónia / negácia / implicitná / kontextová / iné
    return out


def explanations_html(expl: pd.DataFrame, max_samples: int = 10, ids: Optional[Sequence] = None,
                      title: str = "XAI – vysvetlenia") -> str:
    """HTML: pre každý text tri riadky (LIME/SHAP/IG), červená = podpora predikovanej triedy, modrá = proti."""
    import html as _h
    key = "id" if "id" in expl else "sample"
    html = ["<html><head><meta charset='utf-8'><style>body{font-family:sans-serif;max-width:1000px;margin:auto}"
            ".u{padding:1px 2px;border-radius:3px;margin:0 1px}.m{display:inline-block;width:55px;font-weight:bold}"
            f".s{{border-bottom:1px solid #ddd;padding:8px 0}}</style></head><body><h2>{_h.escape(title)}</h2>"
            "<p>Farba: <span style='background:rgba(220,40,40,.6)'>podporuje predikovanú triedu</span> / "
            "<span style='background:rgba(40,90,220,.6)'>pôsobí proti nej</span>. Intenzita je normovaná "
            "v rámci jedného vysvetlenia; presná hodnota sa zobrazí pri prejdení myšou.</p>"]
    groups = list(expl.groupby(key))
    if ids is not None:
        groups = [g for g in groups if g[0] in set(ids)]
    for sid, g in groups[:max_samples]:
        r0 = g.iloc[0]
        tgt = r0.target if "target" in g else r0.pred
        html.append(f"<div class='s'><div><b>#{sid}</b> label={r0.label}, pred={tgt}, {r0.outcome}</div>")
        for _, r in g.iterrows():
            sc = np.array(r.scores); mx = np.abs(sc).max() or 1.0
            toks = []
            for u, s_ in zip(r.units, sc):
                a = abs(s_) / mx * 0.75
                col = f"rgba(220,40,40,{a:.2f})" if s_ > 0 else f"rgba(40,90,220,{a:.2f})"
                toks.append(f"<span class='u' title='{s_:.4f}' style='background:{col}'>{_h.escape(u)}</span>")
            html.append(f"<div><span class='m'>{r.method.upper()}</span>{' '.join(toks)}</div>")
        html.append("</div>")
    html.append("</body></html>")
    return "\n".join(html)


# ----------------------------------------------------------------------------------------------
# 10. Tabuľky a grafy pre DP – generujú sa PRIAMO z experimentálnych výstupov [T9]
# ----------------------------------------------------------------------------------------------
# Farby: pevné poradie (farba patrí entite, nie poradiu): model SlovakBERT/XLM-R a metóda
# LIME/SHAP/IG. Paleta overená na farbosleposť (CVD ΔE ≥ 8); kvôli kontrastu pri tlači nesie
# identitu aj tvar značky a legenda, nikdy iba farba. Ku každému grafu sa ukladá aj CSV s číslami.

MODEL_STYLE = {"slovakbert": ("#257de0", "o", "SlovakBERT"), "xlmr": ("#f47230", "s", "XLM-R")}
METHOD_STYLE = {"lime": ("#257de0", "o", "LIME"), "shap": ("#f47230", "s", "SHAP"), "ig": ("#00b894", "^", "IG")}
DATASET_LABEL = {"toxicsk": "ToxicSK", "hss": "hate_speech_slovak"}


def export_tables(tables: Dict[str, pd.DataFrame], out_dir: str) -> List[str]:
    """[T9] Uloží tabuľky ako CSV (UTF-8 s BOM – otvorí sa správne v Exceli a dá sa vložiť do Wordu)
    a Markdown. Názov súboru = kľúč v slovníku. Vracia zoznam ciest."""
    os.makedirs(out_dir, exist_ok=True); paths = []
    for name, t in tables.items():
        if t is None or not len(t):
            continue
        p = os.path.join(out_dir, f"{name}.csv")
        t.to_csv(p, index=False, encoding="utf-8-sig"); paths.append(p)
        with open(os.path.join(out_dir, f"{name}.md"), "w", encoding="utf-8") as fh:
            fh.write(t.to_markdown(index=False))
    return paths


def _style_axes(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#9c9c9c"); ax.spines[sp].set_linewidth(0.8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
    ax.tick_params(colors="#4a4a4a", labelsize=9)


def fig_rq1_seeds(clf: pd.DataFrame, path: str, metric: str = "macro_f1", metric_label: str = "macro-F1 (test)") -> pd.DataFrame:
    """[T2, T9] RQ1: hodnota metriky pre každý seed (body) a priemer cez seedy (vodorovná čiarka),
    jeden panel na dataset (vlastná os y – datasety sa neporovnávajú [P4]). Vracia tabuľku za grafom."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dss = [d for d in DATASET_LABEL if d in set(clf.dataset)]
    fig, axes = plt.subplots(1, len(dss), figsize=(3.4 * len(dss), 3.2), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        g = clf[clf.dataset == ds]
        for i, m in enumerate([m for m in MODEL_STYLE if m in set(g.model)]):
            col, mk, lab = MODEL_STYLE[m]; v = g[g.model == m][metric].to_numpy()
            ax.scatter(np.full(len(v), i) + np.linspace(-0.08, 0.08, len(v)), v, s=36, color=col, marker=mk,
                       edgecolor="white", linewidth=1, zorder=3, label=lab)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color="#1f1f1f", linewidth=2, zorder=4)
            ax.annotate(f"{v.mean():.3f}", (i + 0.28, v.mean()), va="center", fontsize=8, color="#1f1f1f")
        ax.set_xticks(range(len(MODEL_STYLE))); ax.set_xticklabels([s[2] for s in MODEL_STYLE.values()])
        ax.set_xlim(-0.6, len(MODEL_STYLE) - 0.2); ax.set_title(DATASET_LABEL[ds], fontsize=10, color="#1f1f1f")
        ax.set_ylabel(metric_label, fontsize=9); _style_axes(ax)
    fig.text(0.01, 0.01, "body = seedy 42/43/44, čiarka = priemer", fontsize=8, color="#6b6b6b")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(path, dpi=200); plt.close(fig)
    return clf[["dataset", "model", "seed", metric]]


def fig_methods_by_model(df: pd.DataFrame, metric: str, path: str, metric_label: str,
                         methods: Sequence[str] = ("lime", "shap", "ig"), hline: Optional[float] = None) -> pd.DataFrame:
    """[T9] Priemer metriky s 95 % bootstrap CI pre každú metódu (os x) a model (farba + tvar), jeden
    panel na dataset. df = riadky na úrovni textu so stĺpcami dataset, model, method, metric.
    Vracia tabuľku za grafom (priemer, CI, n)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for (ds, m, me), g in df.groupby(["dataset", "model", "method"]):
        lo, hi = _ci95(g[metric]); rows.append({"dataset": ds, "model": m, "method": me, "n": int(g[metric].notna().sum()),
                                                 "mean": g[metric].mean(), "ci_low": lo, "ci_high": hi})
    t = pd.DataFrame(rows)
    dss = [d for d in DATASET_LABEL if d in set(t.dataset)]
    meths = [x for x in methods if x in set(t.method)]
    fig, axes = plt.subplots(1, len(dss), figsize=(3.6 * len(dss), 3.2), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        for j, m in enumerate([m for m in MODEL_STYLE if m in set(t.model)]):
            col, mk, lab = MODEL_STYLE[m]
            g = t[(t.dataset == ds) & (t.model == m)].set_index("method").reindex(meths)
            x = np.arange(len(meths)) + (j - 0.5) * 0.22
            ax.errorbar(x, g["mean"], yerr=[g["mean"] - g.ci_low, g.ci_high - g["mean"]], fmt=mk, color=col,
                        ms=7, mec="white", mew=1, elinewidth=1.5, capsize=0, label=lab, zorder=3)
        if hline is not None:
            ax.axhline(hline, color="#9c9c9c", linewidth=1, linestyle="--", zorder=1)
        ax.set_xticks(range(len(meths))); ax.set_xticklabels([METHOD_STYLE[x][2] for x in meths])
        ax.set_title(DATASET_LABEL[ds], fontsize=10, color="#1f1f1f"); ax.set_ylabel(metric_label, fontsize=9)
        _style_axes(ax)
    axes[0][-1].legend(frameon=False, fontsize=8, loc="best")
    fig.text(0.01, 0.01, "body = priemer, úsečky = 95 % bootstrap CI", fontsize=8, color="#6b6b6b")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(path, dpi=200); plt.close(fig)
    return t.round(4)
