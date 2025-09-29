import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

# 1.store mode and pipeline train in this file
MODEL_FILE="model.pkl"
PIPELINE_FILE='pipeline.pkl'

# 2.Built the Pipline
def built_pipeline(num_attributes,cat_attributes):

    #created number pipeline
    num_pipeline=Pipeline([
        ("imputer",SimpleImputer(strategy="median")),
        ("scale",StandardScaler())
    ])

    #created categorical pipeline
    cat_pipeline=Pipeline([
        ("onehot",OneHotEncoder(handle_unknown="ignore"))
    ])

    #construct full pipeline
    full_pipeline=ColumnTransformer([
        ("num",num_pipeline,num_attributes),
        ("cat",cat_pipeline,cat_attributes)
    ])

    return full_pipeline



# 3.MODEL_FILE is not created (mean model not train and not store in model.pkl)
if not os.path.exists(MODEL_FILE):
    
    # Let Train Model
    housing=pd.read_csv("housdata.csv")

    #increate column income_cat
    housing["income_cat"]=pd.cut(housing["median_income"],bins=[0.0,1.5,3.0,4.5,6.0,np.inf],labels=[1,2,3,4,5])

    #spilt data 80 and 20 
    split_m=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

    for train_index,test_index in split_m.split(housing,housing["income_cat"]):
        housing.loc[test_index].drop("income_cat", axis=1).to_csv("input.csv", index=False) 
        housing = housing.loc[train_index].drop("income_cat", axis=1) 
    
    # Seperate the house value 
    housing_label=housing["median_house_value"].copy()
    housing_features=housing.drop("median_house_value",axis=1).copy()
    
    #seperated the num_attributes and cat attributes
    num_attributes=housing_features.drop("ocean_proximity",axis=1).columns.tolist()
    cat_attributes=["ocean_proximity"]

    # call Method built_pipeline
    pipeline =built_pipeline(num_attributes, cat_attributes) 
    housing_prepared = pipeline.fit_transform(housing_features)
     
    #Define model
    model = RandomForestRegressor(random_state=42)
    #fit model
    model.fit(housing_prepared, housing_label)

    #store the model in model file
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("Model is trained. Congrats!")
else:
    # Lets do inference
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv('input.csv')
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)
    input_data['median_house_value'] = predictions

    input_data.to_csv("output.csv", index=False)
    print("Inference is complete, results saved to output.csv Enjoy!")
