import pandas as pd 
df = pd.read_csv("sentiment_emotions.csv", encoding='utf-8')
print("\n Sample data:")
print(df.head())
print("\n Data Information:")
print(df.info())
print("\n Columns in dataset:")
print(df.columns)