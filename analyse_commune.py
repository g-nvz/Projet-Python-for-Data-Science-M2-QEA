# Hotel Booking Cancellations Analysis
# Projet Python for Data Science, Gustave Navez et Enzo Pons

# %% Données 

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

dossier = Path(__file__).parent
reservations = pd.read_csv(dossier / "bookings.csv")

# Dossiers où on met les figures
dossier_figures = dossier / "rapport" / "figures"
dossier_figures_exploratoires = dossier / "resultats" / "figures_exploratoires"

dossier_figures.mkdir(parents=True, exist_ok=True)
dossier_figures_exploratoires.mkdir(parents=True, exist_ok=True)


# =====================================================================
# PREMIÈRE PARTIE — GUSTAVE, Q2 Q3 Q5 et Q6
# =====================================================================

# %% Q2 - Répartition des variables

bookings = reservations.copy() # évite les effets de bords 
print("\nGustave — Q2. Répartition des variables")
print(bookings.head())
print(bookings.describe())

plt.figure()
plt.hist(bookings['arrival_date_day_of_month'], bins=31, rwidth=0.5)
plt.title("Réservations selon le jour d'arrivée")
plt.xlabel("Jour du mois d'arrivée")
plt.ylabel("Nombre de réservations")
plt.show()
plt.close()

total = 0
for i in bookings['arrival_date_day_of_month']:
    if i == 12:
        total = total + 1
print("Arrivées prévues le 12 :", total)

total = 0
for i in bookings['arrival_date_day_of_month']:
    if i == 31:
        total = total + 1
print("Arrivées prévues le 31 :", total)

plt.figure()
plt.hist(bookings['arrival_date_week_number'], bins=53, rwidth=0.5)
plt.title("Réservations selon la semaine d'arrivée")
plt.show()
plt.close()

month_order = [
    'January', 'February', 'March', 'April',
    'May', 'June', 'July', 'August',
    'September', 'October', 'November', 'December'
]

reservations_par_mois = bookings['arrival_date_month'].value_counts().reindex(month_order)
print(reservations_par_mois)
fig, ax = plt.subplots(figsize=(12, 5))
reservations_par_mois.plot.bar(ax=ax, rot=45)
plt.xticks(rotation=45, ha='right')
plt.xlabel('Mois')
plt.ylabel('Nombre de réservations')
plt.title('Réservations par mois')
plt.tight_layout()
plt.show()
plt.close(fig)

plt.figure()
plt.hist(bookings['stays_in_weekend_nights'], bins=8, rwidth=0.5)
plt.title("Répartition des nuits de week-end")
plt.show()
plt.close()

print(bookings['stays_in_weekend_nights'].value_counts())
print(bookings['adults'].value_counts())
print(bookings['meal'].value_counts())
print(bookings['country'].value_counts())
print(bookings['market_segment'].value_counts())
print(bookings['distribution_channel'].value_counts())
print(bookings['booking_changes'].value_counts())
print(bookings['deposit_type'].value_counts())
print(bookings['hotel'].value_counts())
print(bookings['customer_type'].value_counts())
print(bookings['reserved_room_type'].value_counts())
print(bookings['assigned_room_type'].value_counts())
print(bookings['adr'].value_counts().head(5))
print(bookings['stays_in_week_nights'].value_counts())
print(bookings['required_car_parking_spaces'].value_counts())
print(bookings['total_of_special_requests'].value_counts())


# %% Q3 - Interaction entre différentes variables

print("\nGustave — Q3. Croisements descriptifs des réservations")
effectifs_segment_hotel = pd.crosstab(bookings["market_segment"], bookings["hotel"])
fig, ax = plt.subplots(figsize=(10, 5))
effectifs_segment_hotel.plot.bar(ax=ax)
ax.set(title="Market segments by hotel type", xlabel="Market segment", ylabel="Number of bookings")
plt.xticks(rotation=45)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
plt.close(fig)
print(effectifs_segment_hotel)
print(pd.crosstab(bookings["hotel"], bookings["market_segment"], normalize="index") * 100)

fig, ax = plt.subplots(figsize=(10, 5))
pd.crosstab(bookings["market_segment"], bookings["customer_type"]).plot.bar(ax=ax)
ax.set(title="Customer types by market segment", xlabel="Market segment", ylabel="Number of bookings")
plt.xticks(rotation=45)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
plt.close(fig)
print(pd.crosstab(bookings["market_segment"], bookings["customer_type"], normalize="index") * 100)

fig, ax = plt.subplots(figsize=(10, 5))
pd.crosstab(bookings["reserved_room_type"], bookings["hotel"]).plot.bar(ax=ax)
ax.set(title="Reserved room types by hotel", xlabel="Reserved room type", ylabel="Number of bookings")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
plt.close(fig)
print(pd.crosstab(bookings["hotel"], bookings["reserved_room_type"], normalize="index") * 100)

fig, ax = plt.subplots(figsize=(10, 5))
pd.crosstab(bookings["market_segment"], bookings["deposit_type"]).plot.bar(ax=ax)
ax.set(title="Deposit types by market segment", xlabel="Market segment", ylabel="Number of bookings")
plt.xticks(rotation=45)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
plt.close(fig)
print(pd.crosstab(bookings["market_segment"], bookings["deposit_type"], normalize="index") * 100)


# %% Q4 - Répartition des nuitées

print("\nGustave — Q4. Répartition des nuitées")
print(bookings[['stays_in_week_nights', 'country']].value_counts())
print(bookings.groupby('customer_type')['stays_in_weekend_nights'].value_counts(normalize=True).to_string())

# Distributions conditionnelles utilisées dans le texte, avant de regrouper les durées.
for variable in ['country', 'market_segment', 'customer_type']:
    for nuitees in ['stays_in_week_nights', 'stays_in_weekend_nights']:
        print("\n", variable, "×", nuitees)
        print((pd.crosstab(bookings[variable], bookings[nuitees], normalize="index") * 100).round(1))

categories = {
    "country": ["PRT", "GBR", "FRA"],
    "market_segment": ["Online TA", "Offline TA/TO", "Groups"],
    "customer_type": ["Transient", "Transient-Party", "Contract"]
}
titres = ["Pays d'origine", "Segment de marché", "Type de clientèle"]

bookings["nights_group"] = bookings["stays_in_week_nights"]
bookings.loc[bookings["nights_group"] >= 4, "nights_group"] = 4

fig, axes = plt.subplots(1, 3, figsize=(9, 3.5), sharey=True)

for i, variable in enumerate(categories):
    data = bookings[bookings[variable].isin(categories[variable])]
    distribution = (
        data.groupby(variable)["nights_group"]
        .value_counts(normalize=True)
        .unstack(fill_value=0) * 100
    )
    distribution = distribution.reindex(
        index=categories[variable], columns=[0, 1, 2, 3, 4], fill_value=0
    )

    distribution.plot(
        kind="bar",
        stacked=True,
        ax=axes[i],
        colormap="viridis",
        legend=False
    )

    axes[i].set_title(titres[i])
    axes[i].set_xlabel("")
    axes[i].set_ylim(0, 100)
    axes[i].tick_params(axis="x", rotation=28)
    for etiquette in axes[i].get_xticklabels():
        etiquette.set_ha("right")

axes[0].set_ylabel("Pourcentage (%)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    ["0", "1", "2", "3", "4+"],
    title="Nombre de nuitées en semaine",
    loc="upper center",
    ncol=5,
    bbox_to_anchor=(0.5, 1)
)

fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(dossier_figures / "Q4_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)


# %% Q5 - Répartition selon le mois d'arrivée et la chambre réservée

print("\nGustave — Q5. Mois d'arrivée et chambre réservée")
print(bookings.groupby('reserved_room_type')['stays_in_week_nights'].value_counts(normalize=True).to_string())
print(bookings.groupby('reserved_room_type')['stays_in_weekend_nights'].value_counts(normalize=True).to_string())
print(bookings.groupby('arrival_date_month')['customer_type'].value_counts(normalize=True).to_string())
print(bookings.groupby('reserved_room_type')['customer_type'].value_counts(normalize=True).to_string())

for nuitees in ['stays_in_week_nights', 'stays_in_weekend_nights']:
    print("\nMois d'arrivée ×", nuitees)
    distribution = pd.crosstab(bookings["arrival_date_month"], bookings[nuitees], normalize="index")
    print((distribution.reindex(month_order) * 100).round(1).to_string())

# =====================================================================
# DEUXIÈME PARTIE — ENZO Q1, Q3, Q6 et Q7
# =====================================================================

# %% Dépendances pour les modèles

from sklearn import model_selection, preprocessing, compose, pipeline
from sklearn import linear_model, ensemble, metrics, inspection
from sklearn.base import clone
from xgboost import XGBClassifier
# pour dl dans le terminal : pip install xgboost, de même pour les autres packages si besoin


# %%  Données et première exploration

base = reservations.copy()

print(base.head()) # pour voir toute la table, ouvrir dans vs code 

print("Dimensions :", base.shape)


# 5 000 réservations (lignes) et 20 variables (colonnes). Chaque ligne correspond à une réservation 
# dans un hôtel urbain (City Hotel) ou de villégiature (Resort Hotel), variable hotel. 
# La date d’arrivée prévue est décrite par arrival_date_month, arrival_date_week_number et arrival_date_day_of_month,
#  et la durée du séjour par stays_in_week_nights et stays_in_weekend_nights.
# Caractéristiques de la réservation : le nombre d’adultes (adults), les repas (meal), 
# la chambre réservée (reserved_room_type) et la chambre attribuée (assigned_room_type). 
# La clientèle et le circuit de réservation sont décrits par country, customer_type, market_segment et distribution_channel.
# Il y a aussi le tarif journalier moyen (adr), le type de dépôt (deposit_type), les modifications (booking_changes), 
# les places de parking demandées (required_car_parking_spaces) et les demandes particulières (total_of_special_requests).
# canceled indique l’annulation : 1 si la réservation est annulée, 0 sinon.


base["nombre_nuits"] = base["stays_in_week_nights"] + base["stays_in_weekend_nights"] # Nombre total de nuits
mois = ["January", "February", "March", "April", "May", "June", "July",
        "August", "September", "October", "November", "December"]

# Types des colonnes et nombre de valeurs renseignées
base.info()

# Valeurs manquantes 

nombre_manquantes = 0
for colonne in base.columns:
    lignes_manquantes = base[base[colonne].isna()]
    nombre_manquantes += len(lignes_manquantes)
print("Valeurs manquantes :", nombre_manquantes)

#  par colonne, pour voir où elles se trouvent (inutile car 0 NA ici)
for colonne in base.columns:
    lignes_manquantes = base[base[colonne].isna()]
    print(colonne, ":", len(lignes_manquantes))

# Lignes répétées
lignes_repetees = base[base.duplicated()]
print("Lignes répétées :", len(lignes_repetees))

# Nombre de valeurs différentes dans chaque colonne
print(base.nunique())

# Résumé des variables numériques : moyenne, minimum, maximum, quartiles...
print(base.describe().round(2))

# Modalités et effectifs de quelques variables qualis
for variable in ["hotel", "meal", "market_segment", "customer_type", "deposit_type"]:
    print("\n", variable)
    print(base[variable].value_counts())

# Les dix pays les plus représentés
print(base["country"].value_counts().head(10))

# Autres 
sans_adulte = base[base["adults"] == 0]
sans_nuit = base[base["nombre_nuits"] == 0]
tarifs_nuls = base[base["adr"] == 0]
print("Réservations sans adulte :", len(sans_adulte))
print("Réservations sans nuit :", len(sans_nuit))
print("Tarifs nuls :", len(tarifs_nuls))


# %% Fonctions transverses 

# Effectifs et taux d'annulation selon une variable, ou un croisement de variables 
def taux_annulation(base, variable):
    if isinstance(variable, str):
        variable = [variable]
    groupes = base.groupby(variable, observed=True)
    lignes = []
    for modalites, reservations in groupes:
        annulees = reservations[reservations["canceled"] == 1]
        effectif = len(reservations)
        nombre_annulations = len(annulees)
        taux = 100 * (nombre_annulations / effectif)
        if not isinstance(modalites, tuple):
            modalites = [modalites]
        lignes.append(list(modalites) + [effectif, nombre_annulations, taux])
    tableau = pd.DataFrame(lignes, columns=variable + ["effectif", "annulations", "taux"])
    return tableau.set_index(variable)

# Tracer les taux, avec éventuellement une courbe ou une barre par groupe 
def graphique_taux(base, variable, groupe=None, type_graphique="bar"):
    colonnes = variable if groupe is None else [variable, groupe]
    taux = taux_annulation(base, colonnes)["taux"]
    if groupe is not None:
        taux = taux.unstack()
    if variable == "arrival_date_month":
        taux = taux.reindex(mois)
    taux.plot(kind=type_graphique, title="Annulations selon " + variable)
    if type_graphique == "barh":
        plt.xlabel("Taux d'annulation (%)")
    else:
        plt.ylabel("Taux d'annulation (%)")
    plt.tight_layout()
    plt.show()
    plt.close()



# %% Q1 - Quelle est la proportion d'annulations ?

reservations_annulees = base[base["canceled"] == 1]
nombre_annulations = len(reservations_annulees)
taux_global = 100 * (nombre_annulations / len(base))
print("Nombre d'annulations :", nombre_annulations)
print("Taux d'annulation :", round(taux_global, 2), "%")
print(taux_annulation(base, "hotel").round(2))

# Réponse : 1 826 annulations sur 5 000 réservations, soit 36,52 % ; taux de 41,4 % pour les hôtels urbains et 27,3 % pour la villégiature


# %% Q3 - Comment les variables se combinent-elles ?

taux_segments = taux_annulation(base, ["market_segment", "hotel"]) # Taux d'annulation par segment de marché et par hôtel
taux_mois = taux_annulation(base, ["arrival_date_month", "hotel"]) # Taux d'annulation par mois et par hôtel
print(taux_segments.round(1)) 
print(taux_mois["taux"].unstack().reindex(mois).round(1))
graphique_taux(base, "market_segment", "hotel", type_graphique="barh")
graphique_taux(base, "arrival_date_month", "hotel", type_graphique="line")

# Réponse : pour les groupes, 66,8 % d'annulations en ville contre 37,6 % en villégiature. 
# Pour les agences en ligne, les taux sont plus proches (37,6 % contre 36,1 %)
# ==> l'écart entre hôtels dépend du segment. Il se resserre aussi pendant l'été (août).

# autres variables 

croisements = [
    ["market_segment", "customer_type"],
    ["market_segment", "deposit_type"],
    ["customer_type", "total_of_special_requests"],
    ["customer_type", "hotel"],
    ["deposit_type", "customer_type"],
    ["total_of_special_requests", "hotel"]
]

for variables in croisements:
    tableau = taux_annulation(base, variables)
    print(tableau.round(1))

graphique_taux(base, "customer_type", "hotel", type_graphique="barh")
graphique_taux(base, "deposit_type", "customer_type", type_graphique="barh")
graphique_taux(base, "total_of_special_requests", "hotel")


# %% Q6 - Quelles variables sont les plus associées aux annulations ?

# Taux d'annulation selon les caractéristiques de la réservation
for variable in [
    "customer_type", "deposit_type", "total_of_special_requests",
    "required_car_parking_spaces", "distribution_channel", "meal",
    "reserved_room_type", "adults", "booking_changes", "assigned_room_type"
]:
    print("\n", variable)
    print(taux_annulation(base, variable).round(2))

taux_pays = taux_annulation(base, "country").sort_values("effectif", ascending=False)
print("\nLes dix pays les plus représentés :\n", taux_pays.head(10).round(2))
print("\nDurée et tarif selon l'annulation :")
print(base.groupby("canceled")[["nombre_nuits", "adr"]].agg(["mean", "median"]).round(2))
graphique_taux(base, "deposit_type")
graphique_taux(base, "total_of_special_requests")

sans_repetitions = base.drop_duplicates()
valeurs_positives = base[(base["adults"] > 0) & (base["nombre_nuits"] > 0) & (base["adr"] > 0)]
annulees_sans_repetitions = sans_repetitions[sans_repetitions["canceled"] == 1]
annulees_valeurs_positives = valeurs_positives[valeurs_positives["canceled"] == 1]
taux_sans_repetitions = 100 * (len(annulees_sans_repetitions) / len(sans_repetitions))
taux_valeurs_positives = 100 * (len(annulees_valeurs_positives) / len(valeurs_positives))
print("\nSans répétitions :", len(sans_repetitions), "réservations,", round(taux_sans_repetitions, 2), "% d'annulations")
print("Avec adultes, nuits et tarif positifs :", len(valeurs_positives), "réservations,",
      round(taux_valeurs_positives, 2), "% d'annulations")

# Réponse Q6 : le dépôt non remboursable est associé à 598 annulations sur 600 
# Cela ne prouve pas que cette politique provoque les annulations car les clients
# et les segments peuvent être différents et il manque l'historique 
# Sans demande spéciale, le taux est de 46,1 %, contre environ 23 % avec une ou deux.
# La durée est bien moins discriminante seule : médiane de 3 nuits dans les deux cas.
# Rq : enlever les répétitions fait passer le taux global de 36,52 à 32,85 %.



# %% Q7 - Prédire les annulations : 
# On va comparer trois modèles de classification binaire (logit, forêt et XGBoost) pour prédire l'annulation d'une réservation

# préparation des donées
# on sépare les réservations en trois ensembles, train, validation et test 


# Comme la base contient des lignes répétées, un découpage aléatoire classique
# pourrait les répartir des deux côtés donc nous gardons les réservations aux caractéristiques identiques dans le même ensemble
def separer(base):
    colonnes = base.columns.drop(["canceled", "nombre_nuits"]).tolist()
    groupes = base.groupby(colonnes, sort=False).ngroup()
    plis = pd.Series(0, index=base.index)
    repartition = model_selection.StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=42)
    for numero, (_, indices) in enumerate(repartition.split(base, base["canceled"], groupes)):
        plis.iloc[indices] = numero
    return base.loc[plis >= 2], base.loc[plis == 1], base.loc[plis == 0]

# Encoder les catégories et, pour le logit, normaliser les nombres (pour que les coefficients soient comparables)
def preparer_modele(modele, X, normaliser=False):
    qualitatives = X.select_dtypes(exclude="number").columns
    quantitatives = X.select_dtypes(include="number").columns
    reference = "first" if normaliser else None
    encodage = preprocessing.OneHotEncoder(
        min_frequency=30, handle_unknown="infrequent_if_exist", drop=reference,
        sparse_output=False) ## On regroupe les modalités présentes moins de 30 fois dans l'apprentissage, pour éviter de créer des colonnes reposant sur très peu de réservations
    traitement_nombres = "passthrough"
    if normaliser:
        traitement_nombres = preprocessing.StandardScaler()
    preparation = compose.ColumnTransformer([
        ("categories", encodage, qualitatives),
        ("nombres", traitement_nombres, quantitatives)])
    return pipeline.Pipeline([("preparation", preparation), ("modele", modele)])


#  Choix des hyperparamètres selon l'AP sur la validation 
def choisir_modele(modeles, X_train, Y_train, X_validation, Y_validation, normaliser=False):
    meilleure_ap = -1
    for numero, modele in enumerate(modeles, 1):
        candidat = preparer_modele(modele, X_train, normaliser)
        candidat.fit(X_train, Y_train)
        probabilites = candidat.predict_proba(X_validation)[:, 1]
        ap = metrics.average_precision_score(Y_validation, probabilites)
        print("Réglage", numero, "- AP validation =", round(ap, 3))
        if ap > meilleure_ap:
            meilleure_ap = ap
            meilleur_modele = candidat
    return meilleur_modele


# Calcul des indicateurs de performance (seuil de 0.5)
def evaluer(Y, probabilites):
    prediction = probabilites >= 0.5
    return {"AP": metrics.average_precision_score(Y, probabilites),
            "AUC": metrics.roc_auc_score(Y, probabilites),
            "Precision": metrics.precision_score(Y, prediction, zero_division=0),
            "Rappel": metrics.recall_score(Y, prediction, zero_division=0),
            "F1": metrics.f1_score(Y, prediction, zero_division=0)}

# Variables utilisées  
# Le dépôt, le tarif, le parking et les demandes sont a part, car leur disponibilité au moment de la réservation est pas clair 
variables = ["hotel", "arrival_date_month", "meal", "country", "market_segment",
             "distribution_channel", "reserved_room_type", "customer_type",
             "adults", "nombre_nuits", "stays_in_weekend_nights"]

# On répartit la base en cinq parties (plis) : trois pour l'apprentissage, une pour la validation et une pour le test (à peu près 60 20 20)
train, validation, test = separer(base)
X_train, Y_train = train[variables], train["canceled"]
X_validation, Y_validation = validation[variables], validation["canceled"]
X_test, Y_test = test[variables], test["canceled"]
print("Tailles train / validation / test :", len(train), len(validation), len(test))

# codage et normalisation appris sur X_train dans chaque pipeline 
# Les modalités comptant moins de 30 réservations sont regroupées par l'encodeur (cf. préparer_modele)
# Un seul logit, sans pénalisation ; une modalité sert de référence pour chaque variable qualitative
logit = preparer_modele(linear_model.LogisticRegression(C=float("inf"), max_iter=2000),
                       X_train, normaliser=True)
logit.fit(X_train, Y_train)

forets = []
for profondeur, taille_feuille in [(4, 20), (8, 20), (8, 10)]:
    forets.append(ensemble.RandomForestClassifier(n_estimators=200,
        max_depth=profondeur, min_samples_leaf=taille_feuille, random_state=42, n_jobs=1))
foret = choisir_modele(forets, X_train, Y_train, X_validation, Y_validation)

modeles_xgboost = []
for profondeur, arbres, taux_apprentissage in [(2, 100, 0.05), (3, 150, 0.05), (3, 200, 0.1)]:
    modeles_xgboost.append(XGBClassifier(max_depth=profondeur, n_estimators=arbres,
        learning_rate=taux_apprentissage, random_state=42, n_jobs=1, tree_method="hist"))
xgboost = choisir_modele(modeles_xgboost, X_train, Y_train, X_validation, Y_validation)

modeles = {"Logit": logit, "Foret": foret, "XGBoost": xgboost}
resultats = {}
for nom, modele in modeles.items():
    resultats[nom] = evaluer(Y_validation, modele.predict_proba(X_validation)[:, 1])
comparaison = pd.DataFrame(resultats).T
nom_retenu = comparaison["AP"].idxmax()
meilleur_modele = modeles[nom_retenu]

# Repère pour comparer : donner à chaque réservation la proportion d'annulations du train
annulations_train = train[train["canceled"] == 1]
proportion_train = len(annulations_train) / len(train)
probabilites_naives = pd.Series(proportion_train, index=Y_validation.index)
comparaison.loc["Naif"] = evaluer(Y_validation, probabilites_naives)
print("\nComparaison sur validation :\n", comparaison.round(3))
print("Modèle retenu :", nom_retenu)

# On mélange les valeurs de chaque variable puis on recalcule l'AP 
# de sorte que, plus l'AP baisse, plus le modèle utilise cette variable pour ses prédictions
importance = inspection.permutation_importance(meilleur_modele, X_validation,
    Y_validation, scoring="average_precision", n_repeats=10, random_state=42)
importance_variables = pd.Series(importance.importances_mean, index=variables).sort_values(ascending=False)
print("\nImportance des variables sur validation :\n", importance_variables.round(3))

# Réponse : AP de validation de 0,731 pour le logit, 0,776 pour la forêt,
# 0,786 pour XGBoost. On retient XGBoost, avec 200 arbres de profondeur 3.
# Le pays, le segment et la clientèle sont les variables les plus utilisées 


##########################
# comparaison avec les 4 variables en + (le dépôt, le tarif, le parking et les demandes )
# pour voir si elles améliorent les prédictions 
variables_completes = variables + ["deposit_type", "adr", "required_car_parking_spaces",
                                 "total_of_special_requests"]
extension = preparer_modele(clone(meilleur_modele.named_steps["modele"]), train[variables_completes],
                            normaliser=(nom_retenu == "Logit"))
extension.fit(train[variables_completes], Y_train)
print("\nAvec les quatre variables supplémentaires :")
print(pd.Series(evaluer(Y_validation, extension.predict_proba(validation[variables_completes])[:, 1])).round(3))

# Avec les quatre variables supplémentaires, l'AP atteint 0,832.

##########################

# %% Évaluation finale sur le test

# Réapprendre sur train + validation avec le réglage choisi, puis évaluer sur test 
train_validation = pd.concat([train, validation]).sort_index()
modele_final = clone(meilleur_modele)
modele_final.fit(train_validation[variables], train_validation["canceled"])
probabilites_test = modele_final.predict_proba(X_test)[:, 1]
prediction_test = probabilites_test >= 0.5
scores_test = pd.Series(evaluer(Y_test, probabilites_test))
matrice = pd.DataFrame(metrics.confusion_matrix(Y_test, prediction_test),
    index=["Maintenue", "Annulee"], columns=["Predite maintenue", "Predite annulee"])
print("\nScores sur test :\n", scores_test.round(3))
print("\nMatrice de confusion :\n", matrice)

# Réponse : AP de 0,769 sur test. 203 annulations détectées sur 365,
# avec 78 fausses alertes : la précision vaut 72,2 % et le rappel 55,6 % 



# Pour conserver un tableau choisi à la fin, par exemple :
# comparaison.to_csv(dossier / "comparaison_modeles.csv")


######################
# fin 
######################

# %%

# %% Graphiques pour le rapport

libelles_fr = {
    "City Hotel": "Urbain", "Resort Hotel": "Villégiature",
    "Aviation": "Transport aérien", "Complementary": "Offert",
    "Corporate": "Entreprises", "Direct": "Direct", "Groups": "Groupes",
    "Offline TA/TO": "Agences hors ligne", "Online TA": "Agences en ligne",
    "Contract": "Contrat", "Group": "Groupe",
    "Transient": "Individuelle", "Transient-Party": "Indiv. liée",
    "No Deposit": "Sans dépôt", "Non Refund": "Non remboursable",
    "Refundable": "Remboursable",
    "January": "Janv.", "February": "Févr.", "March": "Mars",
    "April": "Avr.", "May": "Mai", "June": "Juin", "July": "Juil.",
    "August": "Août", "September": "Sept.", "October": "Oct.",
    "November": "Nov.", "December": "Déc."
}

# Fonction pour jolie graphique pour le rapport, avec les effectifs et les taux d'annulation
def graphique_rapport(variable, titre, fichier, groupe=None):
    colonnes = variable if groupe is None else [variable, groupe]
    tableau = taux_annulation(base, colonnes)
    taux = tableau["taux"].to_frame("Total")
    effectifs = tableau["effectif"].to_frame("Total")
    if groupe is not None:
        taux = tableau["taux"].unstack()
        effectifs = tableau["effectif"].unstack()
    graphique_dense = len(taux) * len(taux.columns) >= 12
    hauteur_figure = 4.4 if graphique_dense else 3.8
    figure, axe = plt.subplots(figsize=(4.3, hauteur_figure))
    if variable == "arrival_date_month":
        taux = taux.reindex(mois)
        for numero, colonne in enumerate(taux.columns):
            axe.plot(range(12), taux[colonne], marker="o", markersize=2.5,
                     color="C" + str(numero), label=libelles_fr[colonne])
        axe.set_xticks(range(12), [libelles_fr[m] for m in mois], rotation=45, ha="right")
        axe.set_ylabel("Taux d'annulation (%)", fontsize=11)
        axe.set_ylim(0, 60)
    else:
        hauteur = 0.8 / len(taux.columns)
        for numero, colonne in enumerate(taux.columns):
            positions = [i + (numero - (len(taux.columns) - 1) / 2) * hauteur
                         for i in range(len(taux))]
            axe.barh(positions, taux[colonne], height=hauteur * 0.95,
                     color="C" + str(numero), label=libelles_fr.get(colonne, colonne))
            for i, position in enumerate(positions):
                valeur = taux.iloc[i, numero]
                if pd.notna(valeur):
                    texte = f"{valeur:.1f} % (n={int(effectifs.iloc[i, numero])})".replace(".", ",")
                    if graphique_dense:
                        texte = f"n={int(effectifs.iloc[i, numero])}"
                    position_texte, alignement, couleur_texte = valeur + 1, "left", "black"
                    if valeur >= 70:
                        position_texte, alignement = valeur - 1, "right"
                        couleur_texte = "black" if numero == 1 else "white"
                    axe.text(position_texte, position, texte, va="center",
                             ha=alignement, color=couleur_texte, fontsize=10)
        axe.set_yticks(range(len(taux)), [libelles_fr.get(m, str(m)) for m in taux.index])
        axe.set_xlabel("Taux d'annulation (%)", fontsize=11)
        axe.set_xticks([0, 25, 50, 75, 100])
        axe.set_xlim(0, 110)
        axe.grid(axis="x", alpha=0.2)
        axe.set_axisbelow(True)
        axe.invert_yaxis()
    axe.set_title(titre, fontsize=12)
    axe.tick_params(labelsize=11)
    if groupe is not None:
        decalage = -0.32 if variable == "arrival_date_month" else -0.16
        axe.legend(loc="upper center", bbox_to_anchor=(0.5, decalage), ncol=2,
                   frameon=False, fontsize=10)
    figure.tight_layout()
    destination = dossier_figures if fichier in ("figure_06.pdf", "figure_07.pdf") else dossier_figures_exploratoires
    figure.savefig(destination / fichier)
    plt.close(figure)


graphique_rapport("market_segment", "Selon le segment de marché", "figure_01.pdf", "hotel")
graphique_rapport("arrival_date_month", "Selon le mois d'arrivée", "figure_02.pdf", "hotel")
graphique_rapport("customer_type", "Selon le type de clientèle", "figure_03.pdf", "hotel")
graphique_rapport("deposit_type", "Selon le dépôt et la clientèle", "figure_04.pdf", "customer_type")
graphique_rapport("deposit_type", "Selon le type de dépôt", "figure_06.pdf")
graphique_rapport("total_of_special_requests", "Selon les demandes particulières", "figure_07.pdf")
