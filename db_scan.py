import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN


data = pd.read_csv('data.csv') 
X = data[['x', 'y']].to_numpy() 

# اجرای DBSCAN
dbscan = DBSCAN(eps=0.5, min_samples=5)  
dbscan.fit(X)  


labels = dbscan.labels_ 
core_indices = dbscan.core_sample_indices_ 

border_indices = [i for i in range(len(X)) if labels[i] >= 0 and i not in core_indices]
border_points = X[border_indices]  


print("تعداد نقاط مرزی:", len(border_indices))
print("شاخص‌های نقاط مرزی:", border_indices)
print("مختصات نقاط مرزی:")
for i, point in zip(border_indices, border_points):
    print(f"نقطه {i}: {point}")