


#----------##-----------###----------##-----------##

# MODELE DE CLASSIFICATION

#    = PREDICTION MUTLICLASSE =
# 
#( <= 4min / > 4 min et > 5min / >=5min à 6,30 min / 6,30 min - 13min )

#----------##-----------###----------##-----------##



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import f1_score
from imblearn.over_sampling import RandomOverSampler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import precision_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import mean_squared_error, r2_score,  mean_absolute_error, accuracy_score, classification_report
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix



LFB = pd.read_csv("LFB_fusion.csv")


# 1. Pour les incidents nous avons 1782434 entrées et 40 colonnes (Pour Anne : 1782434 et 39 colonnesà
# Pour les mobilisations nous avons 2496800 entrées et 24 colonnes (pour Anne : 2496800 entrées et 24 colonnes aussi)


# Nombre de NaN dans la Target et suppression des NaN

number_of_nul_target = LFB["FirstPumpArriving_AttendanceTime"].isnull().sum()
print("Nombre de Nan dans la target", number_of_nul_target)


LFB = LFB.dropna(subset=["FirstPumpArriving_AttendanceTime"], axis = 0)

# Nous avons donc bien supprimé les NaN dans la colonne first Pump avant la nomination de celle ci en target et avant le split donc


number_of_nul_target = LFB["FirstPumpArriving_AttendanceTime"].isnull().sum()

# On procède à la suppression des outliers de la variable cible : toutes les valeurs inférieures à 780 sc. sont supprimées

LFB = LFB[LFB["FirstPumpArriving_AttendanceTime"] < 780]

print(LFB["FirstPumpArriving_AttendanceTime"].head(30))


firstpump = LFB["FirstPumpArriving_AttendanceTime"].value_counts().sort_index()

plt.figure(figsize=(10,5))
plt.plot(firstpump.index, firstpump)
plt.title("Distribution du temps d'intervention en secondes")
plt.xlabel("Temps en secondes")
plt.ylabel("Nombre d'unités")
plt.show()


# Création de la variable multiclasse : 

# Inf. ou égal à 240 sc. (4min) = classe 1
# Sup. à 240 (4 min) et inf à 300 (5min) = classe 2
# sup ou égal à 300 (5min) et inf. 378 à (6,30 min) = classe 3
# Sup. ou égal à 378 (6.30 min) et inf. ou égal à 780 (13 min) = classe 4

def categorize_credit(score):
    if score <= 240 :
        return "0"
    elif 240 < score <= 300 :
        return "1"
    elif 300 < score <= 378 :
        return "2"
    elif 378 <= score <= 780 :
        return "3"
    else :
        return "unknown" 
    
LFB["FirstPumpArriving_AttendanceTime"] = LFB["FirstPumpArriving_AttendanceTime"].apply(categorize_credit)


print(LFB["FirstPumpArriving_AttendanceTime"].head())


print("Nombre de lignes dans X_train avant le split et après la suppresion des NaN dans firstPump", {LFB.shape[0]})

# On a un nombre de 1561163 lignes dans le df après la suppression


#LFB["FirstPumpArriving_AttendanceTime"] = LFB["FirstPumpArriving_AttendanceTime"].dropna()
#LFB = LFB.dropna(subset=["FirstPumpArriving_AttendanceTime"])

# CREATION NOUVELLE VARIABLE CATEGORIELLE "VISIBILIE" (à partir de VISIBILITY_AVG_KM )


LFB.loc[(LFB["VISIBILITY_AVG_KM"]<= 2.0, ["Visibility"])] = "très mauvaise"

LFB.loc[(LFB["VISIBILITY_AVG_KM"]>2.0)&(LFB["VISIBILITY_AVG_KM"]<=10), ["Visibility"]] = "moyenne"

LFB.loc[(LFB["VISIBILITY_AVG_KM"]>10), ["Visibility"]] = "très bonne"

LFB = LFB.drop("VISIBILITY_AVG_KM", axis = 1)

print(LFB.isnull().sum())

print(LFB.info())



# SELECTION DES VARIABLES IMPORTANTES : 

LFB = LFB[['CalYear', 'HourOfCall', 'StopCodeDescription', 'PropertyCategory','Easting_rounded', 'Northing_rounded','FirstPumpArriving_AttendanceTime', 'DeployedFromStation_Name','OPINION', 'Visibility']]




# ETAPE DU X TRAIN ET X TEST 

#Variables explicatives :
feats = LFB.drop(columns = "FirstPumpArriving_AttendanceTime", axis = 1)

#Variable_cible :
target = LFB["FirstPumpArriving_AttendanceTime"]



# (I) SEPARATION DU JEU DE DONNEES SPLIT DU DF (X TRAIN , X TEST)

X_train, X_test, y_train, y_test = train_test_split(feats, target, test_size = 0.2,random_state = 42)


# (a) On standardise les variables Calyear et Hour of Call avec StandardScaler, après le split et avant les encodages. 
# Ce sont les seules variables numériques qui ne sont pas sur une échelle similaire (Les autres en effet sont encodées - 1 ou 0)

scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

cols_to_scale =["CalYear", "HourOfCall"]


X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

print("Nombre de lignes dans X_train après le split ", {X_train.shape[0]})
# Il y a 1,248,930  dans X train avant le split
print("Nombre de lignes dans y_train après le split", {y_train.shape[0]})
# Il y a 1,248,930  dans y train avant le split

# Elles ont donc le meme nombre de lignes !!!!! le pb se trouve dans l'encodage.



pd.DataFrame({"count NaN ": feats.isna().sum(), "percent NaN ": feats.isna().sum()*100/feats.shape[0]})

# (Suppression des NaN dans 3 colonnes deployedfromstationNAME Opinion, et visibility )
# REEXPLICATION : ici on applique le dropna à un subset : le dropna ne s'appliquera qu'à ces trois colonnes. 
# Ici le axis 0 signifit qu'il s'applique aux lignes. Si on avait axis 1 cela s'appliquerait aux colonnes
#

X_train_cleaned = X_train.dropna(subset = ["DeployedFromStation_Name", "OPINION","Visibility"], axis = 0)
X_test_cleaned = X_test.dropna(subset = ["DeployedFromStation_Name", "OPINION","Visibility"], axis = 0)

print("Nombre de lignes dans X_train", {X_train_cleaned.shape[0]})


#-----------------------------#-----------------------------#-----------------------------
#(II) ENCODAGE DES VARIABLES 
#-----------------------------#-----------------------------#-----------------------------

#-----------------------------#-----------------------------#-----------------------------
# (a) Etape du frequency Encoding pour "DeployedFromStation_Name"
#-----------------------------#-----------------------------#-----------------------------


def frequency_encoding(column) :
    freq_map = column.value_counts()
    return column.map(freq_map)

freq_transformer = FunctionTransformer(frequency_encoding, validate = False)

X_train["DeployedFromStation_NameEncoded"] = freq_transformer.fit_transform(X_train["DeployedFromStation_Name"])

X_test["DeployedFromStation_NameEncoded"] = freq_transformer.transform(X_test["DeployedFromStation_Name"])

print()

print(X_train.head())

X_train["Easting_roundedEncoded"] = freq_transformer.fit_transform(X_train["Easting_rounded"])

X_test["Easting_roundedEncoded"] = freq_transformer.transform(X_test["Easting_rounded"])

X_train["Northing_roundedEncoded"] = freq_transformer.fit_transform(X_train["Northing_rounded"])

X_test["Northting_roundedEncoded"] = freq_transformer.transform(X_test["Northing_rounded"])

X_train.drop(["DeployedFromStation_Name", "Easting_rounded", "Northing_rounded"], axis = 1, inplace= True)

X_test.drop(["DeployedFromStation_Name", "Easting_rounded", "Northing_rounded"], axis = 1, inplace= True)

X_train.fillna(-1, inplace=True)
y_train.fillna(-1, inplace=True)

print(X_train.isnull().sum())
print(X_test.isnull().sum())
print(y_train.isnull().sum())

print(X_train.dtypes)
print(X_test.dtypes)

print(X_train.columns)
print(X_test.columns)


print("Nombre de lignes dans X_train après l'application de la valeur la plus fréquente dans deployed, easting et northing ", {X_train.shape[0]})
# Il y a 1,248,930  dans X train avant le split
print("Nombre de lignes dans y_train l'application de la valeur la plus fréquente dans deployed, easting et northing", {y_train.shape[0]})


#-----------------------------#-----------------------------#-----------------------------
#(b) Etape de l'ordinal encding pour "Opinion" et "visibilité"
#-----------------------------#-----------------------------#-----------------------------


# On converti les valeurs de visibility et opinion en str et on remplace les valeurs manquantes par unknown

#Remplacement des NaN des variables Meteo et Visibility par leur mode :
from sklearn.impute import SimpleImputer
import numpy as np
imputer = SimpleImputer(strategy = 'most_frequent')
# Appliquer l'imputation sur les colonnes 'Meteo', 'Visibility' de X_train et X_test
X_train[["OPINION", "Visibility"]] = imputer.fit_transform(X_train[["OPINION","Visibility"]])
X_test[["OPINION","Visibility"]] = imputer.transform(X_test[["OPINION","Visibility"]])

print("le nombre de Nan dans X TRRRRRRAIN et X TEST APRES LE SIMPLE IMPUTER MOST FREQUENT")
print(X_train.isnull().sum())
print(X_test.isnull().sum())


ordinal_columns = ["Visibility", "OPINION"]
X_train[ordinal_columns] = X_train[ordinal_columns].astype(str)
X_test[ordinal_columns] = X_test[ordinal_columns].astype(str)
X_test[ordinal_columns] = X_test[ordinal_columns].fillna("Unknown")
X_train[ordinal_columns] = X_train[ordinal_columns].fillna("Unknown")

print(X_train.head())
print(X_test.head())

h = X_train.isnull().sum()
print(h)
print("Nombre de Nan dans X_train avant ordinal", h)
f = X_test.isnull().sum()
print("Nombre de Nan dans X_test avant ordinal", f)


ordinal_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

X_train[ordinal_columns] = ordinal_encoder.fit_transform(X_train[ordinal_columns])
X_test[ordinal_columns] = ordinal_encoder.transform(X_test[ordinal_columns])

print("LE CONTENU DES DEUX COLONNES APRES L ORDINAL ENCODER")
print(X_train[["Visibility","OPINION"]])
print(X_test[["Visibility","OPINION"]])

X_train["Visibility"] = X_train["Visibility"].astype(float)
X_test["Visibility"] = X_test["Visibility"].astype(float)

X_train["OPINION"] = X_train["OPINION"].astype(float)
X_test["OPINION"] = X_test["OPINION"].astype(float)


#print("Nombre de lignes dans X_train après l'application de la valeur la plus fréquente après l'Ordinal Encoding (deployed, easting et northing) ", {X_train_fqcy.shape[0]})
# Il y a 1,248,930  dans X train avant le split
#print("Nombre de lignes dans y_train l'application de la valeur la plus fréquente après l'ordinal encoding (deployed, easting et northing)", {X_test_fqcy.shape[0]})

#__________________________________#_________________________________

# (c) Etape du One Hot Encoder pour ['StopCodeDescription','PropertyCategory']
#___________________________________________________________________

from sklearn.preprocessing import OneHotEncoder
col_cat = ['StopCodeDescription','PropertyCategory']

# Créer l'encodeur OneHotEncoder
encoder = OneHotEncoder(drop='first', sparse_output=False,  handle_unknown='ignore')

X_train_encoded = encoder.fit_transform(X_train[col_cat])
X_test_encoded = encoder.transform(X_test[col_cat])


# Convertir les matrices numpy en DataFrames pour une meilleure lisibilité
# Créer les noms de colonnes correspondant aux catégories encodées
encoded_columns = encoder.get_feature_names_out(col_cat)

X_train_encoded_df = pd.DataFrame(X_train_encoded, columns=encoded_columns)
X_test_encoded_df = pd.DataFrame(X_test_encoded, columns=encoded_columns)

# Réinitialiser les index avant la concaténation
X_train_fqcy = X_train.reset_index(drop=True)
X_train_encoded_df = X_train_encoded_df.reset_index(drop=True)

X_test_fqcy = X_test.reset_index(drop=True)
X_test_encoded_df = X_test_encoded_df.reset_index(drop=True)

#concaténation des DataFrames
X_train = pd.concat([X_train_fqcy, X_train_encoded_df], axis=1)
X_test = pd.concat([X_test_fqcy, X_test_encoded_df], axis=1)

#Supprimer la colonne originale des variables catégorielles et concaténer avec le jeu X encodé
X_train = X_train.drop(["StopCodeDescription","PropertyCategory","OPINION","Visibility"], axis = 1)
X_test = X_test.drop(["StopCodeDescription","PropertyCategory","OPINION","Visibility"], axis = 1)

X_test.rename(columns={"Northting_roundedEncoded": "Northing_roundedEncoded"}, inplace=True)
X_test["DeployedFromStation_NameEncoded"].fillna(-1, inplace=True)

f = X_train.isnull().sum()
print("le nombre de 0 dans X_train_enc", f)
g = X_test.isnull().sum()
print("le nombre de 0 dans X_testenc,", g)

e = y_train.isnull().sum()
f = y_test.isnull().sum()
print("le nombre de 0 dans y_train", e)
print("Le nombre de 0 dans ytest", f)

print("Nombre de lignes dans X_train", {X_train.shape[0]})


print("Dimenssions de Xtrain :", X_train.shape)
print("Dimenssions de Xtest :", X_test.shape)
print("Dimenssions de ytrain :", y_train.shape)
print("Dimenssions de ytest :", y_test.shape)

#________________________###___________________________________________
                    
# MODELISATION
#_________________________###_________________________________________

# Modèles testés :



# (A) Modele du Deciion Tree classifier 
# (B) Regression Logistique 
# (C) Random Forest Classifier



# (A) Modele du Deciion Tree classifier 

model2 = DecisionTreeClassifier(random_state=42)
model2.fit(X_train, y_train)

y_pred = model2.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")
conf_matrix = confusion_matrix(y_test, y_pred)

print("Le score accuracy pour la Decison Tree Classifier:", accuracy)
print("Le score precision pour la Decison Tree Classifier", precision)
print("Le score recall pour la Decison Tree Classifier:", recall)
print("Le score f1 pour la Decison Tree Classifier", f1)
print("Le score conf_matrix pour la Decison Tree Classifier", conf_matrix)

# Score de metrique pour chacune des classes :

print(classification_report(y_test, y_pred))

# (a) Tableau pour comparer les valeurs prédites avec les valeurs réelle

results =pd.DataFrame({'Vraie_valeur': y_test, 'Prediction': y_pred})
results['Correct'] = results['Vraie_valeur'] == results['Prediction']

bonnes_predictions = results[results['Correct']==True]
print(bonnes_predictions.head())

# b) Tableau synthétisant le nombre de prediction et les valeurs vraies

y_test_series = pd.Series(y_test, name="Real")
y_pred_series = pd.Series(y_pred, name="Predicted")

Real_counts = y_test_series.value_counts().sort_index()
pred_counts = y_pred_series.value_counts().sort_index()

summary = pd.DataFrame({'Real_count': Real_counts, 'Predicted_count': pred_counts}).fillna(0).astype(int)

print(summary)

# (c) Graphique des variables les plus importantes pour la prédiction 

# On récupère l'importance des features depuis l'attribut feature_importances_

importances = model2.feature_importances_

feature_names = X_train.columns

# On créer un data frame 

feat_importances = pd.Series(importances, index=feature_names)
feat_importances = feat_importances.sort_values(ascending= True)

plt.figure(figsize=(10,8))
feat_importances.plot(kind='barh')
plt.title("importance des variables explicatives")
plt.xlabel("Score d'importance")
plt.ylabel("Score d'importance")
plt.tight_layout()
plt.show()

# B. Regression Logistique :

model3 = LogisticRegression(random_state=42)
model3.fit(X_train, y_train)

y_pred = model3.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")
conf_matrix = confusion_matrix(y_test, y_pred)

print("Le score accuracy pour la regression logistique est de:", accuracy)
print("Le score precision pour la regression logistique est de", precision)
print("Le score recall pour la regression logistique est de:", recall)
print("Le score f1 pour pour la regression logistique est de", f1)
print("Le score conf_matrix pour la regression logistique est de", conf_matrix)

rmse= np.sqrt(15882)
print(rmse)

# Score de metrique pour chacune des classes :

print(classification_report(y_test, y_pred))

# b) Tableau synthétisant le nombre de prediction et les valeurs vraies pour la Regression Logistique

y_test_series = pd.Series(y_test, name="Real")
y_pred_series = pd.Series(y_pred, name="Predicted")

Real_counts = y_test_series.value_counts().sort_index()
pred_counts = y_pred_series.value_counts().sort_index()

summary = pd.DataFrame({'Real_count': Real_counts, 'Predicted_count': pred_counts}).fillna(0).astype(int)

print(summary)



# (C) Random Forest Classifier





rf_model = RandomForestClassifier(
    n_estimators=200,       # nombre d’arbres
    max_depth=None,        # profondeur max (None = jusqu'à pureté)
    random_state=42,       # pour la reproductibilité
    n_jobs=-1              # utilise tous les cœurs disponibles
)

rf_model.fit(X_train, y_train)

# Prédictions
y_pred = rf_model.predict(X_test)

# Évaluation
print("Accuracy :", accuracy_score(y_test, y_pred))
print("\nRapport de classification :\n", classification_report(y_test, y_pred))
print("\nMatrice de confusion :\n", confusion_matrix(y_test, y_pred))
