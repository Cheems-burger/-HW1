import numpy as np
import pandas as pd
from itertools import product
from mlp_model import MLP
from data_loader import load_eurosat

if __name__ == '__main__':
    X_train, X_val, X_test, y_train, y_val, y_test, class_names = load_eurosat("./EuroSAT_RGB")
    y_train_one_hot = np.eye(10)[y_train]

    hidden_sizes = [128, 256]           
    learning_rates = [0.01, 0.001]      
    lambdas = [0.001, 0.0001]           
    epochs = 10                         
    batch_size = 64
    lr_decay = 0.95
    lr_decay_epochs = 10
    early_stop_patience = 3             

    results = []
    total_combos = len(hidden_sizes) * len(learning_rates) * len(lambdas)
    count = 0

    for hidden, lr, lam in product(hidden_sizes, learning_rates, lambdas):
        count += 1
        print(f"\n[{count}/{total_combos}] 测试: hidden={hidden}, lr={lr}, lam={lam}")
        model = MLP(input_size=12288, hidden_size=hidden, output_size=10,
                    activation='ReLU', lamda=lam)
        model.train(X_train, y_train_one_hot, X_val, y_val,
                    epochs=epochs, batch_size=batch_size, lr=lr,
                    lr_decay=lr_decay, lr_decay_epochs=lr_decay_epochs,
                    early_stop_patience=early_stop_patience,
                    verbose=True)          
        val_acc = model.accuracy(X_val, y_val)
        results.append({
            'hidden_size': hidden,
            'learning_rate': lr,
            'lambda': lam,
            'val_acc': val_acc
        })
        print(f"验证准确率: {val_acc:.4f}")

    df = pd.DataFrame(results)
    df.to_csv('hyperparam_results.csv', index=False)
    best = df.loc[df['val_acc'].idxmax()]
    print(f"hidden_size: {best['hidden_size']}")
    print(f"learning_rate: {best['learning_rate']}")
    print(f"lambda: {best['lambda']}")
    print(f"验证集准确率: {best['val_acc']:.4f}")