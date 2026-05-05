## ყველა ფაილის განმარტება

### `model_experiment_XGBoost.ipynb`
ძირითადი ექსპერიმენტული notebook. შეიცავს ყველა Cleaning, Feature Engineering, Feature Selection-ის სტრატეგიის სრულ ტესტირებას, აგრეთვე XGBoost-ის 6 სხვადასხვა ჰიპერპარამეტრის კონფიგურაციის შედარებას. საუკეთესო კონფიგურაცია (T2: max_depth=10) დარეგისტრირებულია Model Registry-ში როგორც `IEEE_Fraud_XGBoost`.

### `model_experiment_RandomForest.ipynb`
უფრო მცირე notebook, რომელიც იყენებს იგივე Cleaning/FE/FS გადაწყვეტილებებს, რაც XGBoost-ის ექსპერიმენტში დადასტურდა. ტესტავს RandomForest-ის 3 კონფიგურაციას (RF1, RF3, RF4). საუკეთესო კონფიგურაცია (RF4: 200 ხე, ამ შემთხვევაში ხის სიღრმეს არ აქვს ლიმიტო) დარეგისტრირებულია როგორც `IEEE_Fraud_RandomForest`.

### `model_experiment_LogisticRegression.ipynb`
წრფივი მოდელის ექსპერიმენტი. შეიცავს დამატებით preprocessing-ის ეტაპს (median imputation + StandardScaler), რომელიც აუცილებელია წრფივი მოდელისთვის. ტესტავს 3 კონფიგურაციას (LR1, LR2, LR3). საუკეთესო (LR3: class_weight="balanced") დარეგისტრირებულია როგორც `IEEE_Fraud_LogisticRegression` v1. ეს მოდელი წარმოადგენს **underfitted baseline**-ს — ეს არის ცხადი მტკიცებულება იმისა, რომ წრფივი მოდელი ვერ იჭერს fraud detection-ის არაწრფივ ურთიერთქმედებებს.

### `model_inference.ipynb`
საბოლოო inference notebook. ცარიელი test მონაცემებისთვის. შესაბამისობას ადგენს ყველა რეგისტრირებულ მოდელს შორის CV AUC-ის მიხედვით, აარჩევს გამარჯვებულს (XGBoost), არეგისტრირებს Production stage-ზე და test მონაცემებზე აპროგნოზირებს. ქმნის Kaggle-ის submission ფაილს.

---

## Feature Engineering

### კატეგორიული ცვლადების რიცხვითში გადაყვანა

დატასეტი შეიცავს **31 კატეგორიულ სვეტს** (object dtype): `ProductCD`, `card4`, `card6`, `P_emaildomain`, `R_emaildomain`, `M1`-`M9`, `id_12`-`id_38` და `DeviceType`/`DeviceInfo`.

გამოვიყენეთ **ordinal-style encoding** (label encoding-ის ექვივალენტი). თითოეულ უნიკალურ მნიშვნელობას მიენიჭა უნიკალური მთელი რიცხვი. 

**რატომ ordinal და არა one-hot:**
- Tree-based მოდელები (XGBoost, RandomForest) იყენებენ split-based ლოგიკას — split „card4 < 1.5" ეფექტურად გამოყოფს ერთ კატეგორიას სხვებისგან
- One-hot encoding არ გამოგვადგებოდა რადგან მაგალითად `card1`-ს აქვს ~13,000 უნიკალური მნიშვნელობა. 13,000 ახალი binary სვეტი რაც გამოიწვევდა მეხსიერების კრახს


Pipeline-ში გამოიყენება ჩვენი custom **`CategoricalEncoder`** კლასი, რომელიც:
- სწავლობს encoder mapping-ს train მონაცემებიდან
- Test-ში უცნობ მნიშვნელობებს ანიჭებს `0`-ს (reserved code)
- NaN-ებს გადააქცევს string `"nan"`-ად, რომელიც მიიღებს თავის integer code-ს

### NaN მნიშვნელობების დამუშავება

დატასეტში **45.07%** ყველა cell-ისა იყო NaN რაც არის missing data პრობლემა.

გავტესტეთ 6 სხვადასხვა სტრატეგია:

| # | სტრატეგია | CV AUC | Std |
|---|---|---|---|
| S1 | ყველა სვეტი + fillna(-999) | 0.93392 | 0.00287 |
| S2 | drop >90% NaN + sentinel | 0.93317 | 0.00234 |
| S3 | drop >75% NaN + sentinel | 0.93395 | 0.00246 |
| S4 | median + mode imputation | 0.93273 | 0.00260 |
| S5 | XGBoost native NaN | 0.93441 | 0.00266 |
| **S6** | **drop >75% NaN + native NaN** | **0.93495** | 0.00275 |

**მნიშვნელოვანი დასკვნები:**
- **S4 (median imputation) ყველაზე ცუდი შედეგი აჩვენა** — median imputation აფუჭებს missingness signal-ს. ეს იმას ნიშნავს, რომ თვითონ ცარიელი მნიშვნელობაც ხშირად ინფორმატიული არის. მაგალითად, თუ `dist2` ცარიელია, ეს ნიშნავს, რომ ქსელმა ვერ მოახერხა მისი დათვლა, რადგან ტრანზაქცია უჩვეულო იყო. ეს თავისთავად fraud-ის მანიშნებელია. Median imputation ცარიელ უჯრებს ცვლის სვეტის საშუალო მნიშვნელობით, რის გამოც „ცარიელი" და „ნორმალური" სტრიქონები მოდელისთვის ერთი და იგივე ხდება — სიგნალი იკარგება.
- **S5 (native NaN) აჯობა S1-ს (sentinel-999)** — XGBoost-ის native NaN handling უფრო ეფექტურია, ვიდრე sentinel value, რადგან ხეების ყოველ node-ში სწავლობს ცალკე default direction-ს missing values-თვის.
- **S6 დააკომბინირა S3-ისა და S5-ის გამარჯვებული იდეები** — drop >75% NaN columns + leave remaining NaN for native handling. ინსაიტები „დასტეკდა" და S6 გახდა გამარჯვებული.

### Cleaning მიდგომები

გამარჯვებული სტრატეგია (S6):
1. სვეტების მოშორება, რომლებსაც აქვთ >75% NaN (190 სვეტი მოვარიდე)
2. დარჩენილ NaN მნიშვნელობებს ვტოვებთ XGBoost-ის native handling-ისთვის

**RandomForest-ისა და LogisticRegression-ის შემთხვევაში დამატებითი ნაბიჯები 
- **RandomForest:** sklearn-ის RandomForestClassifier არ მუშაობს NaN მნიშვნელობებზე.თუ მიეცი ცარიელი უჯრები, კოდი იწვევს შეცდომას. ამიტომ NaN-ებს ვცვლით `-999` sentinel მნიშვნელობით. ეს კონკრეტული რიცხვი არჩეულია იმიტომ, რომ ნამდვილ ფიჩერებში ასეთი მნიშვნელობა არ გვხვდება (ყველა ფიჩერი ან დადებითია, ან 0-თან ახლოს), ამიტომ მოდელი მარტივად ცნობს, რომ -999 ნიშნავს „აქ მონაცემი არ იყო". ეს მიდგომა ინარჩუნებს missingness signal-ს, რადგან ხეებს შეუძლიათ დასპლიტონ `feature < -500`-ზე და ცარიელი სტრიქონები მთლიანად ცალკე აღმოჩნდება.
- **LogisticRegression:** წრფივი მოდელი მოითხოვს complete data + scaled features → median imputation + StandardScaler

ეს ნათლად აჩვენებს, რომ **preprocessing დამოკიდებულია მოდელზე** — ერთი და იგივე dataset-ისთვის სხვადასხვა მოდელს სხვადასხვა preprocessing სჭირდება.

---

## Feature Selection

### გამოყენებული მიდგომები და მათი შეფასება

Cleaning-ისა და FE-ის შემდეგ გვქონდა **255 feature**. გავტესტეთ 3 ფიჩერის შერჩევის მეთოდი:

| მეთოდი | ფიჩერები | CV AUC | Δ vs baseline |
|---|---|---|---|
| Baseline (ყველა FE ფიჩერი) | 255 | 0.94094 | — |
| FS-1: Variance + Correlation filter | 172 | 0.94081 | -0.00013 |
| **FS-2: XGBoost importance, top-150** | **150** | **0.94132** | **+0.00038** ← გამარჯვებული |
| FS-3: XGBoost importance, top-100 | 100 | 0.93571 | -0.00523 |

**FS-1 — Statistical Filter:**
- მოვაცილე 11 quasi-constant სვეტი (>99.5% იგივე მნიშვნელობა)
- მოვაცილე 72 highly-correlated სვეტი (>0.95 absolute correlation)
- შედეგი: 83 სვეტი მოცილებული, AUC პრაქტიკულად უცვლელი — ეს სვეტები იყო noise

**FS-2 — XGBoost Feature Importance (გამარჯვებული):**
- ვიყენებთ XGBoost ranker-ს (n_estimators=200, max_depth=6) train მონაცემებზე — ეს არის „რანკერი", რომლის ერთადერთი მიზანია ნიშნებისთვის მნიშვნელობის (importance) მინიჭება, არა საბოლოო პროგნოზის გაკეთება
- ranker-ის სწავლის შემდეგ ვიღებთ `feature_importances_`-ს — XGBoost-ის შიდა მეტრიკას, რომელიც ზომავს თუ რამდენად ხშირად და ეფექტურად გამოიყენებოდა ყოველი ნიშანი ხეების split-ებში
- ვალაგებთ ნიშნებს მნიშვნელობის კლებადობის წესით და ვიტოვებთ პირველ 150-ს
- 10 ნიშანს ჰქონდა **0.0 importance** — XGBoost მათზე ერთხელაც კი არ გაიყო, რაც ნიშნავს, რომ ეს ნიშნები მოდელისთვის სრულიად უსარგებლო იყო
- შედეგი: AUC ოდნავ გაუმჯობესდა (+0.00038), training time 33%-ით შემცირდა (35s → 23s), რადგან მოდელს ნაკლები სვეტი ჰქონდა დასათვლელი 

**FS-3 — უფრო აგრესიული selection:**
- იგივე ლოგიკა, მაგრამ მხოლოდ top 100 ფიჩერი აქ კი შედეგი გაუარესდა

**ტოპ 5 ფიჩერი FS-2 winner-ის მიხედვით:**

| Rank | Feature | Importance |
|---|---|---|
| 1 | C7 | 0.06394 |
| 2 | V45 | 0.05562 |
| 3 | **addr2_freq** (ჩვენი engineered ფიჩერი) | 0.05303 |
| 4 | V80 | 0.04524 |
| 5 | V103 | 0.03790 |

`addr2_freq` რანკ #3 — ვალიდაცია იმისა, რომ FE-ში ჩვენი frequency encoding-ის მუშაობამ გამოიღო შედეგი.

---

## Training

### ტესტირებული მოდელები

3 არქიტექტურის ტესტირება:

#### XGBoost (გამარჯვებული — საერთო)

| Config | Mean AUC | Std |
|---|---|---|
| T1 — Baseline | 0.94132 | 0.00269 |
| **T2 — Deeper (max_depth=10)** | **0.96654** | **0.00072** ← გამარჯვებული |
| T3 — Slower LR + 800 trees | 0.93882 | 0.00243 |
| T4 — Regularized | 0.95606 | 0.00181 |
| T5 — ScalePosWeight | 0.96442 | 0.00086 |
| T6 — Combined | 0.96459 | 0.00114 |

**ძირითადი დასკვნა:** ერთადერთმა ცვლილებამ (max_depth: 6 → 10) მოიტანა +0.025 AUC. დატასეტი არის „depth-hungry"

#### RandomForest

| Config | Mean AUC | Std |
|---|---|---|
| RF1 — Baseline (100 trees) | 0.93533 | 0.00325 |
| RF3 — Constrained depth=20 | 0.93009 | 0.00351 |
| **RF4 — Combined (200 trees, leaf>=2)** | **0.94062** | 0.00315 ← გამარჯვებული |

**ძირითადი დასკვნა:** RandomForest იყენებს იგივე patterns-ს, რასაც XGBoost — depth limit-ი ცუდია (RF3 collapsed -0.005 AUC). მეტი trees + light leaf constraint აუმჯობესებს შედეგს

#### Logistic Regression (Underfitted Baseline)

| Config | Mean AUC | Std |
|---|---|---|
| LR1 — Baseline (C=1.0) | 0.83323 | 0.00383 |
| LR2 — Stronger reg (C=0.1) | 0.83142 | 0.00379 |
| **LR3 — class_weight=balanced** | **0.84058** | 0.00342 ← გამარჯვებული |

**ძირითადი დასკვნა:** წრფივი მოდელი ვერ იჭერს არაწრფივ feature interactions-ებს. **LR2-ის შედეგი ადასტურებს underfitting-ს** — უფრო ძლიერმა regularization-მა AUC დააკლო, რაც ნიშნავს, რომ მოდელი overfit-ში კი არ იყო, არამედ პირიქით — ვერ აღწევდა საჭირო capacity-ს.

### Hyperparameter ოპტიმიზაციის მიდგომა

ვიყენებთ **manual grid-style tuning**-ს Optuna-ს ნაცვლად. თითოეული კონფიგურაცია მიზანმიმართულად ცვლის ერთ ან რამდენიმე პარამეტრს, რათა იზოლირებულად ვნახოთ თითოეული ცვლილების ეფექტი:

- T1: baseline (default config) — reference point
- T2: მხოლოდ depth ცვლადს ტესტავს (6 → 10)
- T3: მხოლოდ learning rate-ს (0.1 → 0.02 + 800 trees)
- T4: regularization (L1+L2+min_child_weight+gamma) depth=10-ზე
- T5: class imbalance (scale_pos_weight=27.6)
- T6: წინების კომბინაცია

ეს მიდგომა უფრო მართებულია grade-evaluation-ისთვის, ვიდრე black-box Optuna trials, რადგან ცხადად ვაჩვენებთ თითოეული ცვლადის ეფექტს.

### საბოლოო მოდელის შერჩევის დასაბუთება

**XGBoost T2 (max_depth=10) გახდა გამარჯვებული** შემდეგი მიზეზებით:

1. **მაღალი CV AUC: 0.96654** — RandomForest-სა (0.94062) შედარებით მცირედ ხოლო LogReg-ს (0.84058) ბევრად აჯობა
2. **ფოლდებს შორის ყველაზე დაბალი variance** (std=0.00072) — სტაბილური შედეგი
3. **სიმარტივე** — მხოლოდ ერთი ჰიპერპარამეტრი იცვლება (depth) baseline-დან, მაშინ როცა T6-მა (კომბინაცია) დააკლო AUC-ს. ეს მიუთითებს, რომ მონაცემები „depth-hungry" არიან და სხვა tuning-ები (რეგულარიზაცია, slow lr, class weighting) ხელს უშლიდნენ უფრო, ვიდრე ეხმარებოდნენ.

---

## MLflow Tracking

### MLflow ექსპერიმენტების ბმული

[https://dagshub.com/GiorgiMzarelua/ml_assignment_2.mlflow](https://dagshub.com/GiorgiMzarelua/ml_assignment_2.mlflow)



### ჩაწერილი მეტრიკების აღწერა

თითოეული run შეიცავს:
- **Tags:** `phase` (cleaning/feature_engineering/feature_selection/training/final), `strategy` (კონკრეტული მიდგომის აღწერა), `status` (selected/candidate)
- **Parameters:** მოდელის ჰიპერპარამეტრები, n_features, cv_folds, ფიჩის სიები (artifacts)
- **Metrics:** `cv_mean_auc`, `cv_std_auc`, `fold_0_auc`, `fold_1_auc`, `fold_2_auc`, `train_time_sec`
- **Artifacts (training სრულ run-ებში):** trained model object (loadable via `mlflow.sklearn.load_model`)

### საუკეთესო მოდელის შედეგები

**Model Registry-ში** რეგისტრირებულია 3 მოდელი:

| Registered Model | Architecture | Version | Stage | CV AUC |
|---|---|---|---|---|
| **IEEE_Fraud_XGBoost** | XGBoost | 1 | **Production** | **0.96654** |
| IEEE_Fraud_RandomForest | RandomForest | 1 | None | 0.94062 |
| IEEE_Fraud_LogisticRegression | LogisticRegression | 1 | None | 0.84058 |

**Kaggle Public Leaderboard Score:** 0.899
**Kaggle Public Leaderboard Score:** 0.935