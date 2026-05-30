import numpy as np

class LinearRegression:
    """Linear Regression implemented from scratch using gradient descent"""
    
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.cost_history = []
    
    def fit(self, X, y):
        """Train the model using gradient descent"""
        n_samples, n_features = X.shape
        
        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradient descent
        for i in range(self.n_iterations):
            # Forward pass: make predictions
            y_predicted = np.dot(X, self.weights) + self.bias
            
            # Calculate cost (Mean Squared Error)
            cost = (1 / n_samples) * np.sum((y_predicted - y) ** 2)
            self.cost_history.append(cost)
            
            # Calculate gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
        
        return self
    
    def predict(self, X):
        """Make predictions on new data"""
        y_predicted = np.dot(X, self.weights) + self.bias
        return y_predicted
    
    def score(self, X, y):
        """Calculate R-squared score"""
        y_predicted = self.predict(X)
        ss_total = np.sum((y - np.mean(y)) ** 2)
        ss_residual = np.sum((y - y_predicted) ** 2)
        r2_score = 1 - (ss_residual / ss_total)
        return r2_score