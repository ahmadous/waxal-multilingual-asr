# WAXAL Multilingual ASR — Google WAXAL ASR Challenge (Zindi)

Système de reconnaissance vocale (ASR) multilingue pour trois langues bantoues —
**Lingala (`lin`), Shona (`sna`), Luganda (`lug`)** — dans le cadre du
[Google WAXAL ASR Challenge](https://zindi.africa/competitions/google-waxal-asr-challenge)
($10 000, clôture 02/08/2026).

- **Métrique** : moyenne pondérée `0.5·WER + 0.5·CER` (score public ≈ `1 − erreur`).
- **Données** : [`google/WaxalNLP`](https://huggingface.co/datasets/google/WaxalNLP) (HuggingFace).
- **Phase 2 (classement final)** : audio inédit, **sans label de langue** → un **seul modèle
  multilingue** qui s'auto-débrouille est requis.

## Statut

| Étape | Modèle | Score public | Notes |
|------|--------|--------------|-------|
| Baseline | `facebook/mms-1b-all` zero-shot | **0.7290** | Pipeline de soumission validé |
| Fine-tuning | `w2v-BERT-2.0` + DoRA (joint CTC) | en cours | Pipeline validé end-to-end (smoke test OK) |
| Fine-tuning | `mms-300m` + DoRA (joint CTC) | à lancer | Variante jumelle (Cissokho) |

## Notebooks (répartition équipe)

> ⚠️ Collaboration = **équipe Zindi obligatoire** (max 4). Partager du code/soumissions
> hors équipe = disqualification. Formez l'équipe avant toute soumission.

| Notebook | Encodeur | Méthode | Assigné |
|---|---|---|---|
| `01_baseline_mms_submission.ipynb` | MMS-1B (zero-shot) | inférence directe | ✅ fait (0.7290) |
| `02_finetune_w2vbert_ctc.ipynb` | w2v-BERT-2.0 (600M) | DoRA, joint CTC | papa |
| `03_finetune_mms300m_ctc.ipynb` | mms-300m | DoRA, joint CTC | Cissokho |

Pipeline commun (débuggé) : vocab graphème unifié · streaming interleavé lin/sna/lug ·
DoRA r=32/α=64 · éval WER/CER · inférence + soumission. Pour le vrai run :
`SMOKE_TEST=False` + **Save Version / Commit** (session interactive Kaggle instable).

## Données

Répartition (Train.csv = splits HF `train`+`validation`) :

| Langue | Labellisé | Test (Phase 1) | Poids test |
|--------|-----------|----------------|-----------|
| Lingala | 16 240 | 1 866 | 44 % |
| Shona | 15 817 | 1 749 | 41 % |
| Luganda | 6 119 | 638 | 15 % |

- Champ `id` HuggingFace ↔ `id` Zindi : correspondance exacte (`lug_96114` = row 0 de `lug_asr/test`).
- Split HF `unlabeled` énorme (sna ≈ 85 k) → réservoir pour pseudo-labeling.
- ⚠️ Les transcriptions du split `test` sont publiques sur HF — **interdiction de les lire**
  pour soumettre (disqualification). Le code ne lit que `id` et `audio`.

Les CSV ne sont pas versionnés (voir `.gitignore`) ; télécharger depuis Zindi ou reconstruire depuis HF.

## Structure

```
waxal-asr/
├── 01_baseline_mms_submission.ipynb   # Baseline MMS-1B zero-shot + pipeline soumission (Kaggle T4)
├── data/                              # CSV Zindi (non versionnés) + dataset-metadata.json Kaggle
├── README.md
└── .gitignore
```

## Reproduire la baseline (Kaggle)

1. Uploader `Train.csv`, `Test.csv`, `SampleSubmission.csv` en Dataset Kaggle `waxal-asr-zindi-data`.
2. Importer `01_baseline_mms_submission.ipynb`, attacher le dataset, activer **GPU T4**.
3. Fournir un token HuggingFace (dataset public, login recommandé).
4. *Run all* → génère `submission_mms1b_zeroshot.csv` (les prédictions vides sont
   remplies pour éviter le rejet Zindi « missing entries »).

## Décision technique (fondée sur les benchmarks WAXAL-NET / Ethio-ASR)

**CTC > autorégressif** sur ces 3 langues bantoues, surtout sur le CER (= 50 % du score).
MMS/CTC affiné bat Whisper **et** Gemma-3n (que pousse le starter officiel).

Architecture cible :

```
Audio 16 kHz → Encodeur CTC multilingue (MMS-1B ou w2v-BERT-2.0)
             → affinage JOINT lin+sna+lug, vocab graphème unifié, DoRA (r=32, α=64)
             → décodage beam search + KenLM n-gram (pyctcdecode)
             → normalisation post-hoc
```

## Feuille de route

- [x] Baseline MMS-1B zero-shot + pipeline soumission (0.7290)
- [ ] Nettoyage données (~30 lignes CSV cassées) + vocabulaire graphème unifié
- [ ] Fine-tuning CTC multilingue joint + DoRA
- [ ] KenLM n-gram + beam search (gain WER)
- [ ] Pseudo-labeling sur split `unlabeled` (priorité lingala)
- [ ] Sélection Phase 2 : robustesse > score public

## Licence données

Données de la compétition sous CC-BY-SA 4.0.
