import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("customer_data.csv")

for col in ["Recency", "Frequency", "Monetary"]:
    df[col] = df[col].fillna(df[col].median())

features = df[["Recency", "Frequency", "Monetary"]]
scaled_features = StandardScaler().fit_transform(features)

inertia = []
for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(scaled_features)
    inertia.append(model.inertia_)

plt.plot(range(1, 11), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("K")
plt.ylabel("Inertia")
plt.show()

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(scaled_features)

sns.scatterplot(data=df, x="Recency", y="Frequency", hue="Cluster")
plt.show()

sns.scatterplot(data=df, x="Frequency", y="Monetary", hue="Cluster")
plt.show()

print(df.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean())

sns.countplot(data=df, x="Cluster", hue="Cluster", legend=False)
plt.show()
