import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#Load and Prepare Data
df = pd.read_csv('delhi_aqi.csv')

#Drop rows with missing values
df = df.dropna()

#Single Feature and Target (Week 1)
x = df['pm25'].values
y = df['aqi'].values
m = len(x)
print(f'Training Examples: {m}')

#Initializing Weights
w = 0.0
b = 0.0

#Cost Function
def compute_cost(x, y, w, b):
    m = len(x)
    total_cost = 0.0

    for i in range(m):
        f_wb = w * x[i] + b         #Prediction Equation
        cost = (f_wb - y[i])**2     #Squared Error Equation
        total_cost += cost
    
    return (1/ (2*m)) * total_cost

#Computing Gradient Descent
def compute_gradients(x, y, w, b):
    m = len(x)
    dj_dw = 0.0
    dj_db = 0.0

    for i in range(m):
        f_wb = w * x[i] + b
        error = f_wb - y[i]

        dj_dw += error * x[i]
        dj_db += error

    dj_dw = dj_dw / m
    dj_db = dj_db / m
    return dj_dw, dj_db

#Gradient Descent Loop
def gradient_descent(x, y, w, b, alpha, num_iterations):
    cost_history = []

    for i in range(num_iterations):
        dj_dw, dj_db = compute_gradients(x, y, w, b)

        # Simultaneously update w and b
        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        # Save cost every 100 iterations
        if i % 100 == 0:
            cost = compute_cost(x, y, w, b)
            cost_history.append(cost)
            print(f'Iter {i:5d} | Cost: {cost:.2f} | w: {w:.4f} | b: {b:.4f}')

    return w, b, cost_history

#Run and Evaluate
alpha          = 0.00001
num_iterations = 5000

w, b, cost_history = gradient_descent(x, y, w, b, alpha, num_iterations)

print(f'Final w: {w:.4f}')
print(f'Final b: {b:.4f}')
print(f'Final Cost J: {compute_cost(x, y, w, b):.4f}')

#Plot Learning Curve and Regression Line
plt.figure(figsize=(8,4))
plt.plot(range(0, num_iterations, 100), cost_history, color='steelblue')
plt.title('Learning Curve - Cost J vs Iterations')
plt.xlabel('Iterations')
plt.ylabel('Cost J(w, b)')
plt.tight_layout()
plt.savefig('learning_curve.png')
plt.show()

plt.figure(figsize=(8, 5))
plt.scatter(x, y, color='steelblue', alpha=0.5, label='Actual Data')
plt.plot(x, w * x + b, color='tomato', label=f'f(x) = {w:.2f}x + {b:.2f}')
plt.title('PM2.5 vs AQI - Linear Regression')
plt.xlabel('PM2.5')
plt.ylabel('AQI')
plt.legend()
plt.tight_layout()
plt.savefig('regression_line.png')
plt.show()

np.save('weights_w.npy', np.array([w]))
np.save('weights_b.npy', np.array([b]))
print('Model saved.')