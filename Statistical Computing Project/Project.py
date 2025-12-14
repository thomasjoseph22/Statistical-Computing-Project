# pandas for reading csv file 
import pandas as pd
#scipy.stat is used to import zscore
import scipy.stats as st
#most important library requirred for visualization
import matplotlib.pyplot as plt
#One Hot encoder is used for converting categorical into numerical value
from sklearn.preprocessing import OneHotEncoder
#this is for training and testing model
from sklearn.model_selection import train_test_split
# this is linear regression model
from sklearn.linear_model import LinearRegression
#seaborn is used for heatmap part
import seaborn as sns
# This is for measuring the mean squarred error and r square
from sklearn import metrics
#for the mask in heatmap numpy is requirred
import numpy as np

#uploading the insurance csv into python file so you can open
df=pd.read_csv("insurance.csv")

#to see if the insurance file is uploaded just print it. if it is uploaded then it will provide data. 
print(df.head())

#displaying the information about the dataset
df.info()

#finding if there is any missing value if there is then display the message else it will say no missing values for each column.
missingsum=df.isna().sum()

for column,count in missingsum.items():
    if count>0:
        print(f"Column {column} has {count} missing values")
    else:
        print(f"Column {column} has no missing values")
        
        

# drop the missing values based on the threshold of each column
before=df.shape[1]
mat=df.dropna(thresh=df.shape[0]*0.5,axis=1)
print("dropped columns" if df.shape[1]<before else "no columns dropped")


#diplay the data after the dropping the columns
print(mat.head())

#check for outliers of age,children,bmi. Other variables are like nominal values and label values so no possibility of outliers
plt.subplot(2,2,1)
plt.boxplot(mat['age'])
plt.title("age")
plt.subplot(2,2,2)
plt.boxplot(mat['children'])
plt.title("children")
plt.subplot(2,2,3)
plt.boxplot(mat['bmi'])
plt.title("bmi")
plt.subplot(2,2,4)
plt.boxplot(mat['charges'])
plt.title("charges")
plt.show()


print('print zscore of children',st.zscore(mat["children"]))
print('Print zscore of age',st.zscore(mat["age"]))
print('print zscore of bmi',st.zscore(mat["bmi"]))
print('print zscore of bmi',st.zscore(mat["charges"]))


print("Number of z-score values > 3 for age:", (abs(st.zscore(mat["bmi"]))>3).sum())
print("Number of z-score values > 3 for children:", (abs(st.zscore(mat["age"]))>3).sum())
print("Number of z-score values > 3 for bmi:", (abs(st.zscore(mat["children"]))>3).sum())
print("Number of z-score values > 3 for charges:", (abs(st.zscore(mat["charges"]))>3).sum())


#found there is outliers in the bmi so filtering the values
mat=mat[abs(st.zscore(mat["bmi"]))<3]
mat=mat[abs(st.zscore(mat["age"]))<3]
mat=mat[abs(st.zscore(mat["charges"]))<3]


#initialize encoder
onehot = OneHotEncoder(sparse_output=False, drop='first')

# Select categorical columns
categorical_cols = ['sex', 'smoker', 'region']

# Fit and transform
encoded = onehot.fit_transform(mat[categorical_cols])

# Create a DataFrame from encoded values
encoded_df = pd.DataFrame(encoded, columns=onehot.get_feature_names_out(categorical_cols))

# Drop original columns and add encoded columns
mat = mat.drop(categorical_cols, axis=1)
mat = pd.concat([mat.reset_index(drop=True), encoded_df], axis=1)

#display the data after the transformation
print(mat.head())


#correlation and it's visualization
#The first line find correlate with 2 decimal place
correlate=mat.corr().round(2)
print("correlation",correlate)
mask=np.triu(np.ones_like(correlate,dtype=bool))
#using seaborn it gives heatmap with annotation on it.
dis=sns.heatmap(correlate,vmax=1,vmin=-1,center=0,annot=True,mask=mask)
plt.show()


#y vavlue
y=mat['charges']
#x variable
x=mat.drop('charges',axis=1)

#train test model part and random_state=42 makesure every time you run the code it give consistent result
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.3,random_state=42)   
#this is the instance of linear regression
model=LinearRegression()
#this line find best fit model
model=model.fit(xtrain,ytrain)

#This line print the coefficient of model which is value of y when x increase or the slope
print("Coefficient")
print(model.coef_)
#This line print the intercept of mode which is value of y when x=0
print("The intercept value : ",model.intercept_)


#This print the independent variables
print("Independent Variables:")
print(x.head())


#part where cofficient part is displayed
dft=pd.DataFrame(model.coef_,x.columns,columns=['Coefficient'])
print(dft)

#in prediction contain the predicted y values.
prediction=model.predict(xtest)
#below lines show the scatter plot of the actual value and predicted value
plt.scatter(ytest,prediction)
plt.title("Regression model: Actual vs predicted")
plt.xlabel("Actual")
plt.ylabel("predicted")
plt.grid(True)
plt.show()


#part shows the histogram part
plt.hist(ytest-prediction)
plt.show()


#this line calculate the mean squared error between the actual and predicted values
m1=metrics.mean_squared_error(ytest,prediction)
print("mean square error : ", m1)
#This line calculate the r square 
r2 = metrics.r2_score(ytest, prediction)
print("R² Score:", r2)

#till the changes made are transfer into new csv file
mat.to_csv("after.csv")


#hypothesis testing
corr_age, p_value_age = st.pearsonr(mat['age'], mat['charges'])
print(f"Age vs Charges: Correlation = {corr_age:.3f}, p-value = {p_value_age:.5f}")

corr_bmi, p_value_bmi = st.pearsonr(mat['bmi'], mat['charges'])
print(f"BMI vs Charges: Correlation = {corr_bmi:.3f}, p-value = {p_value_bmi:.5f}")

corr_children, p_value_children = st.pearsonr(mat['children'], mat['charges'])
print(f"Children vs Charges: Correlation = {corr_children:.3f}, p-value = {p_value_children:.5f}")

charges_male = mat[mat['sex_male'] == 1]['charges']
charges_female = mat[mat['sex_male'] == 0]['charges']

t_stat_sex, p_value_sex = st.ttest_ind(charges_male, charges_female)
print(f"Sex vs Charges: t-statistic = {t_stat_sex:.3f}, p-value = {p_value_sex:.5f}")


charges_smoker = mat[mat['smoker_yes'] == 1]['charges']
charges_non_smoker = mat[mat['smoker_yes'] == 0]['charges']

t_stat_smoker, p_value_smoker = st.ttest_ind(charges_smoker, charges_non_smoker)
print(f"Smoker vs Charges: t-statistic = {t_stat_smoker:.3f}, p-value = {p_value_smoker:.5f}")


charges_northwest = mat[mat['region_northwest'] == 1]['charges']
charges_southeast = mat[mat['region_southeast'] == 1]['charges']
charges_southwest = mat[mat['region_southwest'] == 1]['charges']
charges_northeast = mat[(mat['region_northwest'] == 0) & (mat['region_southeast'] == 0) & (mat['region_southwest'] == 0)]['charges']

f_stat_region, p_value_region = st.f_oneway(charges_northwest, charges_southeast, charges_southwest, charges_northeast)
print(f"Region vs Charges: F-statistic = {f_stat_region:.3f}, p-value = {p_value_region:.5f}")
