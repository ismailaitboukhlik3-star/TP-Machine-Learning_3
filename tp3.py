import pandas as pd
import  matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import precision_score, f1_score
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
#partie wahd
df_trans=pd.read_csv("TP3-transactions.csv")
print("La taille du transactions :")
print(df_trans.shape)
print(f"les cinqs prem lignes \n{df_trans.head()} ")
print("Les types des colonnes :")
print(df_trans.dtypes)

print(df_trans["id_operation"].count())#bach nearfu chhal kan qbel manheydo les doublons 
nb_doublons=df_trans.duplicated(subset="id_operation").sum()
print(f"nbrs des doublons pour operation est {nb_doublons}\n")
df_trans=df_trans.drop_duplicates(subset="id_operation")
print(f"nombres des lignes restants est {len(df_trans)}")

nbr_operation=df_trans["fraude"].value_counts()
print("le nombre est ",nbr_operation)
pourcentage=df_trans["fraude"].value_counts(normalize=True)*100
print("la pourecentage est ",pourcentage)
tableau=pd.DataFrame({
         "nombre": df_trans["fraude"].value_counts(),
        "pourcentage":df_trans["fraude"].value_counts(normalize=True)*100
})
tableau.index=["normale" if i == 0 else "fraude" for  i in tableau.index]
print(tableau)

plt.figure(figsize=(6,4))
sns.barplot(x=tableau["pourcentage"],y=tableau.index )
plt.title("Diagramme en barres ")
plt.xlabel("Pourcentage (%)")
plt.ylabel("Type de transaction")
plt.show()

x=df_trans.drop(columns=["id_operation","id_client","resultat_enquete","fraude"])
y=df_trans["fraude"]
print(x.head())
print(y.head())
x_tr,x_temp,y_tr,y_temp=train_test_split(x,y,test_size=(0.4),stratify=y,random_state=42)
x_val,x_ts,y_val,y_ts=train_test_split(x_temp,y_temp,test_size=(0.5),random_state=42,stratify=y_temp)
print("Train :", x_tr.shape)
print("Validation :", x_val.shape)
print("Test :", x_ts.shape) 
pourcentage_tr=y_tr.value_counts(normalize=True)*100
pourcentage_val=y_val.value_counts(normalize=True)*100
pourcentage_ts=y_ts.value_counts(normalize=True)*100
print(pourcentage_tr)
print(pourcentage_val)
print(pourcentage_ts)
#partie juj
num_cols = x.select_dtypes(include=["number"]).columns

cat_cols = x.select_dtypes(exclude=["number"]).columns
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])
model_dummy = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", DummyClassifier(strategy="most_frequent"))
])
model_dummy.fit(x_tr, y_tr)
y_pred_dummy = model_dummy.predict(x_val)
acc_dummy = accuracy_score(y_val, y_pred_dummy)

rec_dummy = recall_score(
    y_val,
    y_pred_dummy,
    zero_division=0
)

print("Accuracy :", acc_dummy)
print("Recall :", rec_dummy)

knn3 = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", KNeighborsClassifier(n_neighbors=3))
])
knn3.fit(x_tr, y_tr)
pred_knn3 = knn3.predict(x_val)
print("Accuracy :", accuracy_score(y_val, pred_knn3))
print("Recall :", recall_score(y_val, pred_knn3, zero_division=0))

knn11 = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", KNeighborsClassifier(n_neighbors=11))
])
knn11.fit(x_tr, y_tr)
pred_knn11 = knn11.predict(x_val)
print("Accuracy :", accuracy_score(y_val, pred_knn11))
print("Recall :", recall_score(y_val, pred_knn11, zero_division=0))

tree3 = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", DecisionTreeClassifier(max_depth=3, random_state=42))
])
tree3.fit(x_tr, y_tr)
pred_train3 = tree3.predict(x_tr)
pred_val3 = tree3.predict(x_val)

print("Decision Tree max_depth=3")
print("Accuracy Train :", accuracy_score(y_tr, pred_train3))
print("Accuracy Validation :", accuracy_score(y_val, pred_val3))

tree_none = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", DecisionTreeClassifier(max_depth=None, random_state=42))
])

tree_none.fit(x_tr, y_tr)

pred_train_none = tree_none.predict(x_tr)
pred_val_none = tree_none.predict(x_val)

print("Decision Tree max_depth=None")
print("Accuracy Train :", accuracy_score(y_tr, pred_train_none))
print("Accuracy Validation :", accuracy_score(y_val, pred_val_none)) 

svm_model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", SVC(kernel="linear"))
])
svm_model.fit(x_tr, y_tr)
pred_svm = svm_model.predict(x_val)
print("Accuracy :", accuracy_score(y_val, pred_svm))
print("Recall :", recall_score(y_val, pred_svm, zero_division=0))

modeles = {
    "Dummy": model_dummy,
    "KNN k=3": knn3,
    "KNN k=11": knn11,
    "Tree depth=3": tree3,
    "Tree depth=None": tree_none,
    "SVM linear": svm_model
}

resultats = []

for nom, modele in modeles.items():
    pred = modele.predict(x_val)

    resultats.append({
        "Modele": nom,
        "Accuracy": accuracy_score(y_val, pred),
        "Precision": precision_score(y_val, pred, zero_division=0),
        "Recall": recall_score(y_val, pred, zero_division=0),
        "F1": f1_score(y_val, pred, zero_division=0)
    })

tableau_final = pd.DataFrame(resultats)
print(tableau_final.round(4))
#paartie tlata
y_pred = tree_none.predict(x_val)
matrice = confusion_matrix(y_val, y_pred, labels=[0, 1])
print(matrice)

plt.figure(figsize=(6,4))

sns.heatmap(
    matrice,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normale", "Fraude"],
    yticklabels=["Normale", "Fraude"]
)

plt.xlabel("Prédictions")
plt.ylabel("Valeurs réelles")
plt.title("Matrice de confusion - Decision Tree")
plt.show()

tree_none = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", DecisionTreeClassifier(
        max_depth=None,
        random_state=42
    ))
])

tree_none.fit(x_tr, y_tr)
proba = tree_none.predict_proba(x_val)[:, 1]
seuils = [0.3, 0.5, 0.7]
for seuil in seuils:

    pred = (proba >= seuil).astype(int)

    tn, fp, fn, vp = confusion_matrix(
        y_val, pred, labels=[0, 1]
    ).ravel()
    precision = precision_score(y_val, pred, zero_division=0)
    recall = recall_score(y_val, pred, zero_division=0)
    print("Seuil :", seuil)
    print("FP :", fp)
    print("FN :", fn)
    print("Precision :", precision)
    print("Recall :", recall)
#partie rab3a
valeurs_k = [1, 3, 5, 11, 21]
f1_train = []
f1_val = []

for k in valeurs_k:
    knn = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", KNeighborsClassifier(n_neighbors=k))
    ])
    knn.fit(x_tr, y_tr)
    pred_train = knn.predict(x_tr)
    pred_val = knn.predict(x_val)
    score_train = f1_score(y_tr, pred_train, zero_division=0)
    score_val = f1_score(y_val, pred_val, zero_division=0)
    f1_train.append(score_train)
    f1_val.append(score_val)
    print("K =", k)
    print("F1 Train :", score_train)
    print("F1 Validation :", score_val)

plt.figure(figsize=(8,5))
plt.plot(valeurs_k, f1_train, marker="o", label="F1 Train")
plt.plot(valeurs_k, f1_val, marker="o", label="F1 Validation")
plt.xlabel("Valeur de k")
plt.ylabel("Score F1")
plt.title("Comparaison des scores F1 pour KNN")
plt.legend()
plt.grid()
plt.show()

profondeurs = [2, 4, 8, None]

for profondeur in profondeurs:

    tree = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=profondeur,
            random_state=42
        ))
    ])

    tree.fit(x_tr, y_tr)
    pred_train = tree.predict(x_tr)
    pred_val = tree.predict(x_val)

    f1_train = f1_score(y_tr, pred_train, zero_division=0)
    f1_val = f1_score(y_val, pred_val, zero_division=0)

    print(f"max_depth = {profondeur}")
    print(f"F1 Train = {f1_train:.4f}")
    print(f"F1 Validation = {f1_val:.4f}")    
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    tree_none,
    x_tr,
    y_tr,
    cv=cv,
    scoring="f1"
)

print("Scores F1 :", scores)
print("Moyenne :", scores.mean())
print("Ecart-type :", scores.std())    

knn_model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", KNeighborsClassifier())
])

param_grid = {
    "classifier__n_neighbors": [3, 5, 9, 15]
}

grid = GridSearchCV(
    knn_model,
    param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

grid.fit(x_tr, y_tr)

print("Meilleur k :", grid.best_params_)
print("Meilleur score F1 :", grid.best_score_)

x_train_val = pd.concat([x_tr, x_val])
y_train_val = pd.concat([y_tr, y_val])
tree_none.fit(x_train_val, y_train_val)
pred_test = tree_none.predict(x_ts)
print("Evaluation finale sur Test")
print("Accuracy :", accuracy_score(y_ts, pred_test))
print("Precision :", precision_score(y_ts, pred_test, zero_division=0))
print("Recall :", recall_score(y_ts, pred_test, zero_division=0))
print("F1 :", f1_score(y_ts, pred_test, zero_division=0))
#partie khamsa

df_logements = pd.read_csv("TP3-logements.csv")
print("Taille du dataset :")
print(df_logements.shape)
print("\nLes cinq premières lignes :")
print(df_logements.head())
print("\nTypes des colonnes :")
print(df_logements.dtypes)
y_reg = df_logements["prix_dh"]
x_reg = df_logements.drop(columns=["id_logement", "prix_dh"])
num_cols_reg = x_reg.select_dtypes(include=["number"]).columns
cat_cols_reg = x_reg.select_dtypes(exclude=["number"]).columns
print("\nVariables numériques :")
print(list(num_cols_reg))
print("\nVariables catégorielles :")
print(list(cat_cols_reg))
print("\nValeurs manquantes :")
print(df_logements.isnull().sum())

x_reg_tr, x_reg_temp, y_reg_tr, y_reg_temp = train_test_split(
    x_reg,
    y_reg,
    test_size=0.4,
    random_state=42
)
x_reg_val, x_reg_ts, y_reg_val, y_reg_ts = train_test_split(
    x_reg_temp,
    y_reg_temp,
    test_size=0.5,
    random_state=42
)
print("Train :", x_reg_tr.shape)
print("Validation :", x_reg_val.shape)
print("Test :", x_reg_ts.shape)

dummy_reg = DummyRegressor(strategy="mean")
dummy_reg.fit(x_reg_tr, y_reg_tr)
pred_dummy = dummy_reg.predict(x_reg_val)
mae_dummy = mean_absolute_error(y_reg_val, pred_dummy)
print("MAE DummyRegressor :", mae_dummy)
print("Prix moyen prédit :", pred_dummy[0])
num_pipeline_reg = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Prétraitement des variables catégorielles
cat_pipeline_reg = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# ColumnTransformer
preprocessor_reg = ColumnTransformer([
    ("num", num_pipeline_reg, num_cols_reg),
    ("cat", cat_pipeline_reg, cat_cols_reg)
])

# Pipeline complète
linear_model = Pipeline([
    ("preprocessing", preprocessor_reg),
    ("regressor", LinearRegression())
])

# Entraînement
linear_model.fit(x_reg_tr, y_reg_tr)

pred_linear = linear_model.predict(x_reg_val)

# Comparaison des prix réels et prédits
comparaison = pd.DataFrame({
    "Prix réel": y_reg_val.values,
    "Prix prédit": pred_linear
})

print(comparaison.head())
mae = mean_absolute_error(y_reg_val, pred_linear)
mse = mean_squared_error(y_reg_val, pred_linear)
rmse = mse ** 0.5
r2 = r2_score(y_reg_val, pred_linear)

print("MAE :", mae)
print("MSE :", mse)
print("RMSE :", rmse)
print("R2 :", r2)

profondeurs = [2, 5, None]

for profondeur in profondeurs:

    model = Pipeline([
        ("preprocessing", preprocessor_reg),
        ("regressor", DecisionTreeRegressor(
            max_depth=profondeur,
            random_state=42
        ))
    ])

    model.fit(x_reg_tr, y_reg_tr)

    pred_tr = model.predict(x_reg_tr)
    pred_val = model.predict(x_reg_val)

    erreur_tr = mean_squared_error(y_reg_tr, pred_tr)
    erreur_val = mean_squared_error(y_reg_val, pred_val)

    print("Profondeur :", profondeur)
    print("Erreur Train :", erreur_tr)
    print("Erreur Validation :", erreur_val)
    print(df_logements.columns.tolist())

trois_logements = x_reg_val.head(3)
print(trois_logements.head(3))
prix_predits = linear_model.predict(trois_logements)

comparaison = pd.DataFrame({
    "Surface": trois_logements["surface_m2"].values,
    "Quartier": trois_logements["quartier"].values,
    "Prix réel": y_reg_val.loc[trois_logements.index].values,
    "Prix prédit": prix_predits
})
comparaison["Erreur absolue"] = abs(
    comparaison["Prix réel"] - comparaison["Prix prédit"]
)
print(comparaison)

modeles_reg = {
    "DummyRegressor": DummyRegressor(strategy="mean"),
    "LinearRegression": LinearRegression(),
    "Tree depth=2": DecisionTreeRegressor(max_depth=2, random_state=42),
    "Tree depth=5": DecisionTreeRegressor(max_depth=5, random_state=42),
    "Tree depth=None": DecisionTreeRegressor(max_depth=None, random_state=42)
}
resultats_reg = []
for nom, regresseur in modeles_reg.items():
    modele = Pipeline([
        ("preprocessing", preprocessor_reg),
        ("regressor", regresseur)
    ])
    modele.fit(x_reg_tr, y_reg_tr)
    pred = modele.predict(x_reg_val)
    mae = mean_absolute_error(y_reg_val, pred)
    rmse = mean_squared_error(y_reg_val, pred) ** 0.5
    r2 = r2_score(y_reg_val, pred)
    resultats_reg.append({
        "Modèle": nom,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })
tableau_reg = pd.DataFrame(resultats_reg)
print(tableau_reg.sort_values(by="RMSE"))


meilleur_nom = tableau_reg.loc[
    tableau_reg["RMSE"].idxmin(), "Modèle"
]
print("Meilleur modèle :", meilleur_nom)


x_train_val = pd.concat([x_reg_tr, x_reg_val])
y_train_val = pd.concat([y_reg_tr, y_reg_val])

meilleur_regresseur = modeles_reg[meilleur_nom]
meilleur_modele = Pipeline([
    ("preprocessing", preprocessor_reg),
    ("regressor", meilleur_regresseur)
])

meilleur_modele.fit(x_train_val, y_train_val)
pred_test = meilleur_modele.predict(x_reg_ts)

print("Résultats sur Test :")
print("MAE :", mean_absolute_error(y_reg_ts, pred_test))
print("RMSE :", mean_squared_error(y_reg_ts, pred_test) ** 0.5)
print("R2 :", r2_score(y_reg_ts, pred_test))

dummy_final = Pipeline([
    ("preprocessing", preprocessor_reg),
    ("regressor", DummyRegressor(strategy="mean"))
])

dummy_final.fit(x_train_val, y_train_val)

pred_dummy_test = dummy_final.predict(x_reg_ts)

print("\nComparaison finale sur Test")

print("Meilleur modèle :", meilleur_nom)
print("MAE :", mean_absolute_error(y_reg_ts, pred_test))
print("RMSE :", mean_squared_error(y_reg_ts, pred_test) ** 0.5)
print("R2 :", r2_score(y_reg_ts, pred_test))

print("\nDummyRegressor")
print("MAE :", mean_absolute_error(y_reg_ts, pred_dummy_test))
print("RMSE :", mean_squared_error(y_reg_ts, pred_dummy_test) ** 0.5)
print("R2 :", r2_score(y_reg_ts, pred_dummy_test))