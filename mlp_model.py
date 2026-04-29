import numpy as np

# 激活函数
def activation_ReLU(x):
    return np.maximum(0, x)

def activation_Sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def ReLU_derivative(z):
    return (z > 0).astype(float)

def Sigmoid_derivative(a):
    return a * (1 - a)

def tanh_derivative(a):
    return 1 - a**2

def Softmax(x):
    x_shifted = x - np.max(x, axis=1, keepdims=True)
    return np.exp(x_shifted) / np.sum(np.exp(x_shifted), axis=1, keepdims=True)

def loss_function(y_pred, y_one_hot, W1, W2, lamda):
    N = y_pred.shape[0]
    ce = -np.sum(y_one_hot * np.log(y_pred + 1e-8)) / N
    l2 = (lamda / 2) * (np.sum(W1**2) + np.sum(W2**2))
    return ce + l2

class MLP:
    def __init__(self, input_size, hidden_size, output_size, activation='ReLU', lamda=0.01):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.activation = activation
        self.lamda = lamda

        self.train_losses = []
        self.val_losses = []
        self.val_accs = []

        # 初始化权重
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))

        self.costs = []

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        if self.activation == 'Sigmoid':
            self.a1 = activation_Sigmoid(self.z1)
        elif self.activation == 'ReLU':
            self.a1 = activation_ReLU(self.z1)
        else:
            self.a1 = tanh(self.z1)

        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = Softmax(self.z2)
        return self.a2

    def backward(self, X, y_one_hot, lr):
        m = X.shape[0]
        error = self.a2 - y_one_hot
        dW2 = (self.a1.T @ error) / m + self.lamda * self.W2
        db2 = np.sum(error, axis=0, keepdims=True) / m

        if self.activation == 'ReLU':
            d_act = ReLU_derivative(self.z1)
        elif self.activation == 'Sigmoid':
            d_act = Sigmoid_derivative(self.a1)
        else:
            d_act = tanh_derivative(self.a1)

        error_hidden = (error @ self.W2.T) * d_act
        dW1 = (X.T @ error_hidden) / m + self.lamda * self.W1
        db1 = np.sum(error_hidden, axis=0, keepdims=True) / m

        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2

    def train(self, X_train, y_train_one_hot, X_val, y_val_int,
              epochs=100, batch_size=64, lr=0.01,
              lr_decay=0.95, lr_decay_epochs=10,
              early_stop_patience=20, verbose=True):
        n_samples = X_train.shape[0]
        best_val_acc = 0.0
        best_weights = None
        no_improve_count = 0
        current_lr = lr

        for epoch in range(epochs):
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train_one_hot[indices]

            epoch_loss = 0.0
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                y_pred = self.forward(X_batch)
                batch_loss = loss_function(y_pred, y_batch, self.W1, self.W2, self.lamda)
                epoch_loss += batch_loss * (end - start)
                self.backward(X_batch, y_batch, current_lr)

            avg_loss = epoch_loss / n_samples
            self.costs.append(avg_loss)
            self.train_losses.append(avg_loss)

            val_probs = self.forward(X_val)                       
            val_pred = np.argmax(val_probs, axis=1)               
            val_acc = np.mean(val_pred == y_val_int)              
            val_ce = -np.mean(np.log(val_probs[np.arange(len(y_val_int)), y_val_int] + 1e-8)) 
            self.val_losses.append(val_ce)
            self.val_accs.append(val_acc)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_weights = (self.W1.copy(), self.b1.copy(),
                                self.W2.copy(), self.b2.copy())
                no_improve_count = 0
            else:
                no_improve_count += 1

            if (epoch + 1) % lr_decay_epochs == 0:
                current_lr *= lr_decay

            if early_stop_patience and no_improve_count >= early_stop_patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch+1}")
                break

            if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch+1}/{epochs}, loss={avg_loss:.4f}, val_acc={val_acc:.4f}, lr={current_lr:.6f}")

        # 恢复最佳权重
        if best_weights is not None:
            self.W1, self.b1, self.W2, self.b2 = best_weights
        if verbose:
            print(f"Training finished. Best validation accuracy: {best_val_acc:.4f}")

    def predict(self, X):
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def accuracy(self, X, y_int):
        pred = self.predict(X)
        return np.mean(pred == y_int)

    def save_weights(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load_weights(self, path):
        data = np.load(path)
        self.W1, self.b1, self.W2, self.b2 = data['W1'], data['b1'], data['W2'], data['b2']
        
