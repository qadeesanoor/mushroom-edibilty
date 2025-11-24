import pandas as pd 
import numpy as np 
import os
import matplotlib.pyplot as plt 
import seaborn as sns 
from sklearn.preprocessing import FunctionTransformer  
from sklearn.preprocessing import OneHotEncoder 
from sklearn.preprocessing import StandardScaler 
from imblearn.over_sampling import RandomOverSampler 
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA 
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import tensorflow as tf
from tensorflow.keras.layers import Input
from imblearn.over_sampling import SMOTE
from tensorflow import keras
import joblib
from sklearn.preprocessing import LabelEncoder
import json
from tensorflow.keras.models import load_model
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix,classification_report

data=pd.read_csv("mushrooms.csv")

data.head()

data.shape

print(data['class'].value_counts(normalize=True) * 100)

data["class"].value_counts()


sns.countplot(data=data , x='class')
plt.title('Number of Mushrooms')

data.columns

data.isnull()

data.isnull().sum()

data.duplicated()

data.duplicated().sum()

categorical_features = [feature for feature in data.columns if data[feature].dtypes == 'O']
print('Number of categorical variables: ', len(categorical_features))
print('*'*80)
print('Categorical variables column name:',categorical_features)

numerical_features = [feature for feature in data.columns if data[feature].dtypes != 'O']
print('Number of numerical variables: ', len(numerical_features))
print('*'*80)
print('Numerical Variables Column: ',numerical_features)

for col in categorical_features:
    sns.countplot(x=col, data=data)
    plt.xticks(rotation=45)
    plt.show()


data = data.drop(columns=['veil-type'])

data.columns

le = LabelEncoder()
data['class'] = le.fit_transform(data['class'])
X = pd.get_dummies(data.drop('class', axis=1))
y = data['class']
columns = X.columns.tolist()

sc = StandardScaler()
X = sc.fit_transform(X)


X

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train.shape, X_test.shape

X_train = X_train.astype(int)
X_test = X_test.astype(int)
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

sns.countplot(x=y_train_smote)
plt.title("Class Distribution After SMOTE")
plt.show()


lr = LogisticRegression(max_iter=2)
lr.fit(X_train_smote, y_train_smote)
y_pred1= lr.predict(X_test)

print("Logistic Regression Confusion Matrix:")
print(confusion_matrix(y_test, y_pred1))


from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test,y_pred1)
conf_matrix=pd.DataFrame(data=cm,columns=['Predicted:0','Predicted:1'],index=['Actual:0','Actual:1'])
plt.figure(figsize = (8,5))
sns.heatmap(conf_matrix, annot=True,fmt='d',cmap="YlGnBu")

print(classification_report(y_test,y_pred1))

y_pred_test = lr.predict(X_test)
test = pd.DataFrame({
    'Actual':y_test,
    'Y test predicted':y_pred_test
})

test.sample(10)

accuracy = {}


print(accuracy_score(y_test, y_pred1))
accuracy[str(lr)] = accuracy_score(y_test, y_pred1)*100

dtc = DecisionTreeClassifier(max_depth=3)
dtc.fit(X_train, y_train)
y_pred2 = dtc.predict(X_test)

from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test,y_pred2)
conf_matrix=pd.DataFrame(data=cm,columns=['Predicted:0','Predicted:1'],index=['Actual:0','Actual:1'])
plt.figure(figsize = (8,5))
sns.heatmap(conf_matrix, annot=True,fmt='d',cmap="YlGnBu")

print(classification_report(y_test,y_pred2))

y_pred_test = dtc.predict(X_test)
test = pd.DataFrame({
    'Actual':y_test,
    'Y test predicted':y_pred_test
})

test.head(5)

print(accuracy_score(y_test, y_pred2))
accuracy[str(dtc)] = accuracy_score(y_test, y_pred2)*100

rfc = RandomForestClassifier(max_depth=5)
rfc.fit(X_train, y_train)
y_pred3 = rfc.predict(X_test)

from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test,y_pred3)
conf_matrix=pd.DataFrame(data=cm,columns=['Predicted:0','Predicted:1'],index=['Actual:0','Actual:1'])
plt.figure(figsize = (8,5))
sns.heatmap(conf_matrix, annot=True,fmt='d',cmap="YlGnBu")

print(accuracy_score(y_test, y_pred3))
accuracy[str(rfc)] = accuracy_score(y_test, y_pred3)*100

model = Sequential([
    Dense(8, activation='relu'), 
    Dense(4, activation='relu'),                     
    Dense(1, activation='sigmoid')
])
model.compile(optimizer=Adam(learning_rate=0.01),
              loss='binary_crossentropy',
              metrics=['accuracy'])
model.fit(X, y, epochs=5, batch_size=64, validation_split=0.2)
loss, accuracy = model.evaluate(X, y)
print(f'Loss: {loss:.4f}, Accuracy: {accuracy:.4f}')

model.summary()

y_pred=model.predict(X_test).flatten()
y_pred=np.round(y_pred)
y_pred[:11]
y_test[:11]
print(classification_report(y_test, y_pred))

print(accuracy_score(y_test, y_pred))
accuracy = accuracy_score(y_test, y_pred) * 100

cm=confusion_matrix(y_test, y_pred)
conf_matrix=pd.DataFrame(data=cm,columns=['Predicted:0','Predicted:1'],index=['Actual:0','Actual:1'])
plt.figure(figsize = (8,5))
sns.heatmap(conf_matrix, annot=True,fmt='d',cmap="YlGnBu")

model.save('mushroom_model.keras', include_optimizer=False)

joblib.dump(sc, "scaler.save")

with open("feature_columns.json", "w") as f:
     json.dump(columns, f)

import joblib
import json
from tensorflow.keras.models import load_model
scaler = joblib.load("scaler.save")
with open("feature_columns.json", "r") as f:
    feature_columns = json.load(f)
model = load_model("mushroom_model.keras")
@tf.function
def predict_fn(input_data):
    return model(input_data, training=False)
def user_input_prediction(model, scaler, feature_columns, user_input_dict):
    user_df = pd.DataFrame([user_input_dict])
    user_encoded = pd.get_dummies(user_df)
    missing_cols = [col for col in feature_columns if col not in user_encoded.columns]
    if missing_cols:
        zeros_df = pd.DataFrame(0, index=user_encoded.index, columns=missing_cols)
        user_encoded = pd.concat([user_encoded, zeros_df], axis=1)
    user_encoded = user_encoded[feature_columns]
    user_scaled = scaler.transform(user_encoded)
    input_tensor = tf.constant(user_scaled, dtype=tf.float32)
    pred = predict_fn(input_tensor).numpy()
    pred_class = (pred > 0.5).astype(int)
    result = "Edible" if pred_class[0] == 0 else "Poisonous"
    print(f"\nPrediction: The mushroom is {result}.")
user_input = {
    'cap-shape': 'convex',
    'cap-surface': 'smooth',
    'cap-color': 'brown',
    'bruises': 'bruises',
    'odor': 'pungent',
    'gill-attachment': 'free',
    'gill-spacing': 'close',
    'gill-size': 'narrow',
    'gill-color': 'black',
    'stalk-shape': 'enlarging',
    'stalk-root': 'equal',
    'stalk-surface-above-ring': 'smooth',
    'stalk-surface-below-ring': 'smooth',
    'stalk-color-above-ring': 'white',
    'stalk-color-below-ring': 'white',
    'ring-number': 'one',
    'ring-type': 'pendant',
    'spore-print-color': 'black',
    'population': 'scattered',
    'habitat': 'urban'
}
user_input_prediction(model, scaler, feature_columns, user_input)

