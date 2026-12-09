#1.import libraries
import pandas as pd
import joblib


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from sklearn.pipeline import Pipeline
# 2.load datasets
credit_df=pd.read_csv("SouthGermanCredit.asc",sep=r"\s+",header=0)
#3. data exploration and cleaning
print(credit_df.head())
print(credit_df.shape)
print("Columname")
print(credit_df.columns.tolist())
print("Targer distribution")
print(credit_df["kredit"].value_counts())
credit_df.info()
print(credit_df.isnull().sum().sum())
print(credit_df.duplicated().sum())


#4. feature and target seperation
x=credit_df.drop("kredit",axis=1)
y=(credit_df["kredit"]==0).astype(int)
print(x.shape)
print(y.value_counts())
#5. train test split
x_train,x_test,y_train,y_test=train_test_split(
    x,y,test_size=0.2,random_state=42,stratify=y 
)
print(x_train.shape)
print(x_test.shape)
print(y_train.value_counts())
print(y_test.value_counts())


#6.data preprocessing
numerical_features=["laufzeit", "hoehe", "alter"]
categorical_features=[col for col in x.columns
                      if col not in numerical_features]
print(len(numerical_features))
print(len(categorical_features))
preprocessor=ColumnTransformer(transformers=[("num",StandardScaler(),numerical_features),
                                             ("cat",OneHotEncoder(handle_unknown="ignore"),categorical_features)])
x_train_processed=preprocessor.fit_transform(x_train)
x_test_processed=preprocessor.transform(x_test)
print(x_train_processed.shape)
print(x_test_processed.shape)
#7. Baseline Model
model=LogisticRegression(max_iter=1000)
model.fit(x_train_processed,y_train)
print("model training completed")
print(model.n_iter_)
y_pred=model.predict(x_test_processed)
print(y_pred)
accuracy=accuracy_score(y_test,y_pred)
print("Accuracy:", accuracy)
print("Accuracy percentage",accuracy*100)
cm=confusion_matrix(y_test,y_pred)
print(cm)
print(classification_report(y_test,y_pred))
#8. balanced model
balanced_model=LogisticRegression(class_weight="balanced",max_iter=1000)
balanced_model.fit(x_train_processed, y_train)
balanced_pred = balanced_model.predict(x_test_processed)
balanced_accuracy = accuracy_score(y_test, balanced_pred)
print("Balanced Model Accuracy:", balanced_accuracy)
balanced_cm = confusion_matrix(y_test, balanced_pred)
print(balanced_cm)
print(classification_report(y_test, balanced_pred))
#9. threshold experiments
x_train_part, x_val, y_train_part, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)
print(x_train_part.shape)
print(x_val.shape)
print(y_train_part.shape)
print(y_val.shape)
preprocessor_new=ColumnTransformer(
    transformers=[
        ("num",StandardScaler(),numerical_features),
        ("cat",OneHotEncoder(handle_unknown="ignore"),categorical_features)
    ]
)
x_train_new = preprocessor_new.fit_transform(x_train_part)

x_val_new = preprocessor_new.transform(x_val)
print(x_train_new.shape)
print(x_val_new.shape)
validation_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)
validation_model.fit(x_train_new, y_train_part)
val_prob = validation_model.predict_proba(x_val_new)
print(val_prob[:5])
val_bad_prob = val_prob[:, 1]
print(val_bad_prob[:5])

val_pred_30 = (val_bad_prob >= 0.30).astype(int)
print(classification_report(y_val, val_pred_30))
val_pred_40 = (val_bad_prob >= 0.40).astype(int)

print(classification_report(y_val, val_pred_40))
val_pred_50 = (val_bad_prob >= 0.50).astype(int)

print(classification_report(y_val, val_pred_50))


#10. Final Model Training and Evaluation
final_preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

final_pipeline = Pipeline([
    ("preprocessing", final_preprocessor),
    ("model", LogisticRegression(
        class_weight="balanced",
        max_iter=1000
    ))
])
final_pipeline.fit(x_train, y_train)
pipeline_prob = final_pipeline.predict_proba(x_test)
pipeline_bad_prob = pipeline_prob[:, 1]
pipeline_pred = (pipeline_bad_prob >= 0.30).astype(int)
print(pipeline_pred[:10])
print("Pipeline Accuracy:",
      accuracy_score(y_test, pipeline_pred))
print(classification_report(y_test, pipeline_pred))
# 12. Load Model

saved_model = joblib.load("credit_risk_model.pkl")

loaded_pipeline = saved_model["pipeline"]
loaded_threshold = saved_model["threshold"]


# 13. Prediction Function

def predict_credit_risk(applicant):
    probability = loaded_pipeline.predict_proba(applicant)
    bad_risk_probability = probability[0, 1]

    if bad_risk_probability >= loaded_threshold:
        return "Bad Risk"
    else:
        return "Good Risk"
# 14. New Applicant Prediction

laufkont = 3
laufzeit = 24
moral = 2
verw = 2
hoehe = 5000
sparkont = 3
beszeit = 4
rate = 3
famges = 3
buerge = 1
wohnzeit = 3
verm = 4
alter = 30
weitkred = 3
wohn = 3
bishkred = 1
beruf = 3
pers = 2
telef = 2
gastarb = 2

new_applicant_manual = pd.DataFrame([{
    "laufkont": laufkont,
    "laufzeit": laufzeit,
    "moral": moral,
    "verw": verw,
    "hoehe": hoehe,
    "sparkont": sparkont,
    "beszeit": beszeit,
    "rate": rate,
    "famges": famges,
    "buerge": buerge,
    "wohnzeit": wohnzeit,
    "verm": verm,
    "alter": alter,
    "weitkred": weitkred,
    "wohn": wohn,
    "bishkred": bishkred,
    "beruf": beruf,
    "pers": pers,
    "telef": telef,
    "gastarb": gastarb
}])

print("Applicant shape:", new_applicant_manual.shape)
print("Predicted Risk:", predict_credit_risk(new_applicant_manual))