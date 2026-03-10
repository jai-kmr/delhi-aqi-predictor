import numpy as np

w = np.load('weights_w.npy')[0]
b = np.load('weights_b.npy')[0]

# Enter expected PM2.5 values for coming months
pm25_values = [330, 90, 60]
months      = ['Month 1', 'Month 2', 'Month 3']

for month, pm25 in zip(months, pm25_values):
    predicted_aqi = w * pm25 + b
    print(f'{month} | PM2.5 = {pm25} | Predicted AQI = {predicted_aqi:.1f}')