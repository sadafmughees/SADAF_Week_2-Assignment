#!/usr/bin/env python
# coding: utf-8

# In[62]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# In[63]:


df = pd.read_csv("sales_data_sample.csv", encoding="cp1252")


# In[64]:


# First 5 rows
df.head()


# In[65]:


# Last 5 rows
df.tail()


# In[66]:


# Shape of the Data
df.shape


# In[67]:


#Column names
df.columns


# In[68]:


#Data types
df.info()


# In[69]:


#: Missing Values Identify
df.isnull().sum()


# # Missing values were identified using isnull().sum().
# #The dataset contained missing values only in categorical columns such as ADDRESSLINE2, STATE, #POSTALCODE, and TERRITORY.
# #These missing values were handled by replacing them with either the most frequent value (mode) or the #label "Unknown".
# #No missing values were found in numerical columns, so no imputation was required for them

# In[70]:


#There is no missing values in Numerical column so Mean/Median do not apply
df['ADDRESSLINE2'].fillna('Unknown', inplace=True)


# In[71]:


df['STATE'].fillna('Unknown', inplace=True)


# In[72]:


df['POSTALCODE'].fillna(df['POSTALCODE'].mode()[0], inplace=True)


# In[73]:


df['POSTALCODE'].fillna('Unknown', inplace=True)


# In[74]:


df['TERRITORY'].fillna('Unknown', inplace=True)


# In[75]:


#Recheck missing values
df.isnull().sum()


# In[76]:


#Check duplicates
df.duplicated().sum()


# # Duplicate records were checked using the duplicated() function.
# #No duplicate records were found in the dataset, so no removal was required.
# 
# 

# In[77]:


#Convert ORDERDATE to datetime
df['ORDERDATE'] = pd.to_datetime(df['ORDERDATE'])


# In[78]:


df.dtypes


# In[79]:


#Convert Numerical Columns to int / float
df.select_dtypes(include=['int64','float64']).columns


# In[80]:


#Explicit conversion
df['QUANTITYORDERED'] = df['QUANTITYORDERED'].astype(int)
df['PRICEEACH'] = df['PRICEEACH'].astype(float)
df['SALES'] = df['SALES'].astype(float)
df['MSRP'] = df['MSRP'].astype(int)


# In[81]:


num_cols = ['ORDERNUMBER','QUANTITYORDERED','ORDERLINENUMBER',
            'QTR_ID','MONTH_ID','YEAR_ID','MSRP']

df[num_cols] = df[num_cols].astype(int)


# In[82]:


df.info()


# # Duplicate records were identified using the duplicated() function and removed to ensure data accuracy.
# #The ORDERDATE column was converted from object type to datetime format for proper time-based #analysis.
# #Numerical columns were reviewed and converted to appropriate integer and float data types to maintain #consistency and enable mathematical operations.
# 
# 
# 

# In[83]:


#Identify text columns
df.select_dtypes(include='object').columns


# In[84]:


df['STATUS'].unique()


# In[85]:


df['STATUS'] = df['STATUS'].str.upper()


# In[86]:


df['STATUS'].unique()


# In[87]:


#Remove extra spaces
df['STATUS'] = df['STATUS'].str.strip()


# In[88]:


#standardize
df['PRODUCTLINE'].unique()
df['DEALSIZE'].unique()
df['TERRITORY'].unique()


# In[89]:


#Convert all values to UPPERCASE
df['TERRITORY'] = df['TERRITORY'].str.upper()


# In[90]:


df['TERRITORY'].unique()


# # The TERRITORY column contained inconsistent casing such as "Japan" and "Unknown" along with uppercase values like "EMEA" and "APAC".
# To maintain consistency across categorical data, all values in the TERRITORY column were standardized to uppercase format.

# In[91]:


df['DEALSIZE'].unique()
df['PRODUCTLINE'].unique()
df['COUNTRY'].unique()


# #The COUNTRY column was reviewed for text consistency.
# Values were already in an appropriate and readable format (Title Case and standard country abbreviations), so no further standardization was required.
# 

# 
# # Exploratory Data Analysis
# 

# In[92]:


#Overall Summary Statistics
df.describe()


# In[93]:


#Categorical Columns Summary
df.describe(include='object')


# In[94]:


#All categorical columns
cat_cols = df.select_dtypes(include='object').columns

for col in cat_cols:
    print(f"\nValue counts for {col}:")
    print(df[col].value_counts())


# In[95]:


#GroupBy Analysis
#PRODUCTLINE wise total sales(SUM)
df.groupby('PRODUCTLINE')['SALES'].sum().sort_values(ascending=False)


# In[96]:


#Average Sales by Category (Mean)
#PRODUCTLINE wise average sales
df.groupby('PRODUCTLINE')['SALES'].mean()


# In[97]:


#Count of Orders by Category
#PRODUCTLINE wise number of orders
df.groupby('PRODUCTLINE')['ORDERNUMBER'].count()


# In[98]:


#Multiple Aggregations Together
#PRODUCTLINE analysis
df.groupby('PRODUCTLINE').agg(
    Total_Sales=('SALES', 'sum'),
    Average_Sales=('SALES', 'mean'),
    Order_Count=('ORDERNUMBER', 'count')
)


# In[99]:


#GroupBy by Region (TERRITORY)
df.groupby('TERRITORY').agg(
    Total_Sales=('SALES', 'sum'),
    Average_Sales=('SALES', 'mean'),
    Orders=('ORDERNUMBER', 'count')
)


# In[100]:


#GroupBy by Country --TOP-10
df.groupby('COUNTRY')['SALES'].sum().sort_values(ascending=False).head(10)


# # GroupBy analysis was performed to summarize sales performance across different categories and regions.
# Aggregation functions such as sum, mean, and count were used to calculate total sales, average sales, and number of orders for each group.
# This analysis provided insights into top-performing product lines, regions, and countries.

# In[101]:


#Identify Top & Bottom Performing Categories
#Top Performing PRODUCTLINE (by Total Sales)
product_sales = df.groupby('PRODUCTLINE')['SALES'].sum().sort_values(ascending=False)

product_sales


# In[102]:


product_sales.head(3)


# In[103]:


#Bottom Performing PRODUCTLINE (by Total Sales)
product_sales.tail(3)


# In[104]:


#Top Performing Regions (TERRITORY)
territory_sales = df.groupby('TERRITORY')['SALES'].sum().sort_values(ascending=False)

territory_sales.head(3)


# In[105]:


#Bottom Performing Regions
territory_sales.tail(3)


# In[106]:


#Top Countries by Sales
df.groupby('COUNTRY')['SALES'].sum().sort_values(ascending=False).head(5)


# # To identify top and bottom performing categories, total sales were aggregated using GroupBy analysis.
# Product lines and regions were ranked based on their total sales contribution.
# This analysis helped highlight high-performing categories driving revenue as well as underperforming segments that may require strategic improvement.
# 

# # STEP 4: DATA VISUALIZATION
# 
# 

# In[107]:


#Data Visualization – Bar Chart (Sales by Category)
#Prepare data (GroupBy)
sales_by_product = df.groupby('PRODUCTLINE')['SALES'].sum().sort_values(ascending=False)


# In[108]:


#Set Seaborn style & color palette
sns.set(style="whitegrid")


# In[109]:


#Create Bar Chart
plt.figure(figsize=(10,6))

sns.barplot(
    x=sales_by_product.index,
    y=sales_by_product.values,
    palette="viridis"
)

# Titles & labels
plt.title("Total Sales by Product Line", fontsize=14)
plt.xlabel("Product Line", fontsize=12)
plt.ylabel("Total Sales", fontsize=12)

# Improve readability
plt.xticks(rotation=45)
plt.tight_layout()

plt.show()


# In[110]:


#Data Visualization – Line Chart Sales Trend Over Time (Year-wise)
#Year-wise total sales
sales_by_year = df.groupby('YEAR_ID')['SALES'].sum().sort_index()


# In[111]:


#Set style
sns.set(style="whitegrid")


# In[112]:


#Create Line Chart
plt.figure(figsize=(10,6))

plt.plot(
    sales_by_year.index,
    sales_by_year.values,
    marker='o',
    linestyle='-'
)

# Titles & labels
plt.title("Year-wise Sales Trend", fontsize=14)
plt.xlabel("Year", fontsize=12)
plt.ylabel("Total Sales", fontsize=12)

# Improve readability
plt.grid(True)
plt.tight_layout()

plt.show()


# In[113]:


#Data Visualization – Histogram
#Distribution of Sales
#Set style & color palette
sns.set(style="whitegrid")


# In[114]:


#Create Histogram
plt.figure(figsize=(10,6))

plt.hist(df['SALES'], bins=30)

plt.title("Distribution of Sales")
plt.xlabel("Sales Amount")
plt.ylabel("Frequency")

plt.show()



# In[115]:


import matplotlib.pyplot as plt

plt.figure(figsize=(10,6))

plt.hist(df['SALES'], bins=30)

plt.title("Distribution of Sales Amount", fontsize=14)
plt.xlabel("Sales Amount", fontsize=12)
plt.ylabel("Frequency", fontsize=12)

plt.tight_layout()
plt.show()


# # The histogram shows the distribution of sales values.
# Most sales are concentrated in the lower to mid-range, while fewer transactions occur at higher sales values, indicating a right-skewed distribution.

# In[116]:


#Scatter Plot: Sales vs Profit (PRICEEACH)
plt.figure(figsize=(10,6))

plt.scatter(
    df['SALES'],
    df['PRICEEACH'],
    alpha=0.6
)

plt.title("Scatter Plot of Sales vs Profit (Price Each)", fontsize=14)
plt.xlabel("Sales Amount", fontsize=12)
plt.ylabel("Profit (Price Each)", fontsize=12)

plt.tight_layout()
plt.show()


# In[117]:


#Color by Territory (Region)


plt.figure(figsize=(10,6))

sns.scatterplot(
    data=df,
    x='SALES',
    y='PRICEEACH',
    hue='TERRITORY'
)

plt.title("Sales vs Profit by Territory")
plt.xlabel("Sales Amount")
plt.ylabel("Profit (Price Each)")

plt.show()


# # This scatter plot visualizes the relationship between sales and profit (PriceEach).
# #It helps identify patterns, trends, and outliers.
# #A positive trend suggests that higher sales are generally associated with higher profit per item.

# In[118]:


#BOX PLOT: Profit (PRICEEACH) by Product Category
plt.figure(figsize=(12,6))

sns.boxplot(
    data=df,
    x='PRODUCTLINE',
    y='PRICEEACH'
)

plt.title("Box Plot of Profit (Price Each) by Product Category", fontsize=14)
plt.xlabel("Product Category", fontsize=12)
plt.ylabel("Profit (Price Each)", fontsize=12)

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# In[119]:


#Outlier Removal using IQR Method
#Category-wise Outlier Removal (PRODUCTLINE wise)


# In[120]:


def remove_outliers_iqr(group, column):
    Q1 = group[column].quantile(0.25)
    Q3 = group[column].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    return group[(group[column] >= lower) & (group[column] <= upper)]


# In[121]:


#Apply function PRODUCTLINE wise
df_no_outliers = df.groupby('PRODUCTLINE', group_keys=False)                   .apply(remove_outliers_iqr, column='PRICEEACH')


# In[122]:


#Check Box Plot Again

plt.figure(figsize=(12,6))

sns.boxplot(
    data=df_no_outliers,
    x='PRODUCTLINE',
    y='PRICEEACH'
)

plt.title("Box Plot After Category-wise Outlier Removal")
plt.xticks(rotation=45)
plt.show()


# In[ ]:





# In[ ]:




