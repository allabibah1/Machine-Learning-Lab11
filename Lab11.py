# ARTI308 - Machine Learning, Lab 11
# Credit Card Customer Segmentation


# Import the libraries you need for data analysis, visualization, preprocessing, clustering, and evaluation.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Read the `CC_GENERAL.csv` file and save it in a dataframe called `df`.
df = pd.read_csv('CC_GENERAL.csv')

# Check the first five rows of the dataset.
print(df.head())

# Check the shape of the dataset.
print(df.shape)

# Check basic information about the dataset using `info()`.
df.info()

# Check summary statistics using `describe()`.
print(df.describe())

# Drop the `CUST_ID` column from the dataframe.
df = df.drop('CUST_ID', axis=1)

# Check the missing values in each column.
print(df.isnull().sum())

# Fill the missing values with the mean of each column.
df = df.fillna(df.mean())

# Check the missing values again to make sure they were handled.
print(df.isnull().sum())

# Create histograms for the numerical columns.
df.hist(figsize=(15, 12), bins=20)
plt.tight_layout()
plt.show()

# Create a correlation heatmap to understand relationships between the features.
plt.figure(figsize=(13, 10))
sns.heatmap(df.corr(), cmap='coolwarm', annot=True, fmt='.2f', annot_kws={'size': 7})
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()

# Create a scatter plot between `BALANCE` and `PURCHASES`.
plt.figure(figsize=(8, 5))
plt.scatter(df['BALANCE'], df['PURCHASES'], alpha=0.5)
plt.xlabel('BALANCE')
plt.ylabel('PURCHASES')
plt.title('Balance vs Purchases')
plt.show()

# Create a scatter plot between `BALANCE` and `CASH_ADVANCE`.
plt.figure(figsize=(8, 5))
plt.scatter(df['BALANCE'], df['CASH_ADVANCE'], alpha=0.5)
plt.xlabel('BALANCE')
plt.ylabel('CASH_ADVANCE')
plt.title('Balance vs Cash Advance')
plt.show()

# Use StandardScaler to scale the data. Save the scaled data in a variable called `X_scaled`.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)
print(X_scaled[:5])

# Create a loop that fits K-Means models for K values from 1 to 10. Save the inertia values in a list called `inertia_values`.
inertia_values = []
K_range = range(1, 11)
for k in K_range:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertia_values.append(model.inertia_)

# Plot the elbow curve.
plt.figure(figsize=(8, 5))
plt.plot(K_range, inertia_values, marker='o')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.xticks(K_range)
plt.show()

# Create a loop that calculates the silhouette score for K values from 2 to 10. Save the scores in a list called `silhouette_scores`.
silhouette_scores = []
K_range = range(2, 11)
for k in K_range:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    silhouette_scores.append(score)

# Plot the silhouette scores.
plt.figure(figsize=(8, 5))
plt.plot(K_range, silhouette_scores, marker='o')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Scores')
plt.xticks(K_range)
plt.show()

# Create a table showing each K value and its silhouette score.
scores_df = pd.DataFrame({'K': list(K_range), 'Silhouette Score': silhouette_scores})
print(scores_df)

# Use `random_state=42` and `n_init=10`.
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)

# Add the final cluster labels to the original dataframe in a new column called `Cluster`.
df['Cluster'] = cluster_labels

# Check the first five rows after adding the cluster labels.
print(df.head())

# Create a summary table using `groupby()` to show the mean values of each feature for each cluster.
cluster_summary = df.groupby('Cluster').mean()
print(cluster_summary.round(2))

# Check how many customers are in each cluster.
print(df['Cluster'].value_counts().sort_index())

# Use PCA with 2 components and plot the clusters.
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df['Cluster'], cmap='viridis', alpha=0.6)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('Customer Segments using PCA')
plt.colorbar(scatter, label='Cluster', ticks=range(4))
plt.show()

# Final Questions and Answers
# 1. Why is this an unsupervised learning problem?
# This is unsupervised learning because there is no target label. K-Means finds groups using the customer features.
# 2. Why did we remove the `CUST_ID` column?
# CUST_ID is only an identification number. It does not describe customer behavior and should not affect the distance between customers.
# 3. Which columns had missing values?
# CREDIT_LIMIT had 1 missing value and MINIMUM_PAYMENTS had 313 missing values.
# 4. How did you handle the missing values?
# I filled missing values with the mean of each numerical column. After that, there were no missing values.
# 5. Why is scaling important before applying K-Means?
# K-Means uses distance. StandardScaler makes features comparable so that large numerical values do not dominate the clustering.
# 6. Which K value did you choose? Explain your answer using the elbow method and silhouette score.
# I chose K = 4. The elbow curve starts to flatten around K = 4 or 5. K = 3 has the highest silhouette score (0.2506), while K = 4 has a lower score (0.1976). I chose four clusters as a trade-off because they separate frequent shoppers from low-activity customers, high-value customers, and cash-advance users.
# 7. Based on the cluster summary table, describe each customer segment in your own words.
# Cluster 0: frequent shoppers with moderate purchases (1236.18 on average) and low cash advance (210.57). Cluster 1: high-value customers with the highest purchases (7681.62) and payments (7288.74). Cluster 2: cash-advance users with high balances (4602.46) and the highest cash advance (4520.72). Cluster 3: low-activity customers with the lowest purchases (269.97) and few purchase transactions.
# 8. Which cluster may represent high-value customers?
# Cluster 1 may represent high-value customers because it has the highest average purchases, payments and credit limit.
# 9. Which cluster may represent customers who rely more on cash advance?
# Cluster 2 relies more on cash advance because it has the highest average cash advance and cash-advance frequency.
# 10. How can a company use these clusters for marketing strategy?
# The company can offer shopping rewards to cluster 0, premium benefits to cluster 1, repayment support and budgeting tools to cluster 2, and suitable reactivation offers to cluster 3.
