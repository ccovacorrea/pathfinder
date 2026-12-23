# Contexte du Défi Pathfinder (Défi IA · Master MAS · Rennes 2)

## 1. Objectif et données
- **Tâche :** Segmentation binaire sur images `512x512` niveaux de gris (`uint8`). Un seul « serpent » en pointillés possède un disque à une extrémité ; prédire le masque binaire de ce serpent (disque compris).
- **Données (déjà dans `./data`) :** `X` `(5000, 512, 512)` uint8, `Y` `(5000, 512, 512)` uint8 (0/1), `X_test` `(2000, 512, 512)` uint8. Déséquilibre : ~0,32 % de pixels positifs.
- **API `pathfinder_data.py` (ne pas modifier, inutile de le relire) :**
  - `load_train() -> (X, Y)`
  - `load_test() -> X_test`
  - `dice_score(pred_bin, target_bin) -> float` (Dice moyen par image)
  - `save_submission(pred_probs, path, expected_shape=X_test.shape)` (écrit le zip)
- **Split fixe (NE JAMAIS MODIFIER) :** `rng = np.random.default_rng(0)`, `perm = rng.permutation(len(X))`, `n_val = 500`, `idx_val, idx_tr = perm[:n_val], perm[n_val:]`. Utiliser un `train_rng` séparé pour les batchs/augmentations.

## 2. Matériel et contraintes (CRITIQUE)
- **GPU :** NVIDIA GeForce RTX 2050 laptop — **4 Go VRAM (`4096 MiB`), TGP 30 W**.
- **Règles obligatoires :**
  - `torch.backends.cudnn.benchmark = True`
  - `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler("cuda")`
  - **Loss impérativement calculée en `float32`** (`logits.float()`) pour éviter l'overflow `fp16` sur `512x512`.
  - Conversion `uint8 -> float32` batch par batch sur GPU ; validation calculée batch par batch sur masques binaires.
  - Garder **`8` canaux max à `512x512`** et **`batch_size=4`** (mesuré : `bs=8` gagne <2% de vitesse pour ~2x plus de VRAM ; 16 canaux à `512x512` ralentit fortement).
  - Ne jamais lancer un hGRU à pleine résolution `512x512`.
- **Budget temps :** `timeout 4200` (1 h 10 max par run). Un run `UNetHGRU(8,16,32,48) steps=10` tourne à **~226 s/ep** (`VRAM max = 860 Mo` en croisière). Pour les améliorations rapides (seuil, TTA, fine-tuning), partir de `best_model.pt` si l'architecture est compatible.
- **Paquets :** Rester sur PyTorch / NumPy déjà installés.

## 3. Métrique, repères et règles
- **Métrique :** `VAL_DICE` (plus haut = mieux). Ne jamais juger sur la `loss` seule.
- **Repères classement public (16/12/2026) :** seuillage `0.2923` | Baseline U-Net `0.6437` | 6e `0.8821` | 5e `0.9752` | 4e `0.9892` | 3e `0.9909` | 2e `0.9959` | 1er `0.9975`.
- **Notre record actuel :** **`VAL_DICE=0.9451`** (`UNetHGRU(8,16,32,48) steps=10`, 223k params, 12 ep, poids dans `best_model.pt` et sauvegarde `best_model_0.9451.pt`).
- **Règles officielles :** Uniquement `train_images.npz`/`train_masks.npz` pour entraîner. Pré-entraîné autorisé si indiqué `[PRETRAINED: nom]` dans `results.log`. Échéance `05/01/2027` (23h59), rendu code+rapport `08/01/2027`. Aucune soumission GitHub automatique.
- **Fichiers protégés :** Ne JAMAIS modifier `pathfinder_data.py`, `contexte.md`, `best_model_0.9451.pt`, `submission_0.9451.zip`, ni le split train/val.
- **Fichiers de sortie candidats :** Toujours écrire dans **`submission_candidate.zip`** et **`best_model_candidate.pt`** (ne jamais écraser `submission.zip` ni `best_model.pt` avant comparaison finale).
- **Affichage obligatoire en fin de script :** `VAL_DICE: 0.XXXX`

## 4. Pistes prioritaires pour passer de `0.9451` vers `0.98–0.997`
Une seule piste ciblée par run, non déjà testée dans `results.log` :
1. **Fine-tuning / prolongation** depuis `best_model.pt` (ex. +10–15 époques à petit lr ou `CosineAnnealingLR` / `OneCycleLR`, et/ou ajout de flips H+V + rotations D4 complètes + bruit léger).
2. **Inférence TTA D4 (8 vues ou 4 rotations) + optimisation du seuil `thr`** sur validation (rapide : tester directement sur `best_model.pt` sans tout réentraîner si besoin).
3. **Architecture hGRU plus expressive à basse résolution** : augmenter `steps` (`10 -> 14` ou `16`), passer le cœur de `48` à `64` canaux à `64x64` (large marge VRAM : `860 Mo / 3700 Mo`), ou ajouter un léger `hGRU` / contexte dilaté à `128x128`.
4. **Supervision / loss** : tester `BCE + Tversky` ou `Focal + Dice`, ou ajouter une tête auxiliaire supervisant tous les tirets / le disque, ou superviser les derniers pas `t` à `128x128`.
5. **Post-traitement ciblé** (uniquement s'il améliore réellement `VAL_DICE`) : petit seuil différent pour la dilatation/squelette ou filtre des pixels isolés loin du masque principal. **Attention :** un filtre de composante connexe naïf casse les pointillés.

## 5. Format `results.log`
Ajouter **une seule ligne** par run :
`YYYY-MM-DD | hypothèse testée [PRETRAINED si applicable] | VAL_DICE=0.XXXX | GARDÉ ou ANNULÉ | courte note`
