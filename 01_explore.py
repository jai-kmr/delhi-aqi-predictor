import pandas as pd
import matplotlib.pyplot as plt

#load the dataset
df = pd.read_csv('delhi_aqi.csv')

#Basic Exploration
print(df.head())
print(df.shape)
print(df.isnull().sum())
print(df[['pm25', 'aqi']].describe())


#Plot AQI over time
plt.figure(figsize=(8, 5))
plt.scatter(df['pm25'], df['aqi'], alpha=0.5, color='steelblue')
plt.title('PM2.5 vs AQI')
plt.xlabel('PM2.5')
plt.ylabel('AQI')
plt.tight_layout()
plt.savefig('pm25_vs_aqi.png')
plt.show()