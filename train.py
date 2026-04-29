import numpy as np
from mlp_model import MLP
from data_loader import load_eurosat

BEST_HIDDEN = 128       
BEST_LR = 0.01
BEST_LAMBDA = 0.0001
EPOCHS = 60             
BATCH_SIZE = 256         
LR_DECAY = 0.95
LR_DECAY_EPOCHS = 20
EARLY_STOP_PATIENCE = 20

def main():
    X_train, X_val, X_test, y_train, y_val, y_test, class_names = load_eurosat("./EuroSAT_RGB")
    y_train_one_hot = np.eye(10)[y_train]

    model = MLP(input_size=12288, hidden_size=BEST_HIDDEN, output_size=10,
                activation='ReLU', lamda=BEST_LAMBDA)
    model.train(X_train, y_train_one_hot, X_val, y_val,
                epochs=EPOCHS, batch_size=BATCH_SIZE, lr=BEST_LR,
                lr_decay=LR_DECAY, lr_decay_epochs=LR_DECAY_EPOCHS,
                early_stop_patience=EARLY_STOP_PATIENCE, verbose=True)

    # 保存训练历史
    np.save('train_losses.npy', model.train_losses)
    np.save('val_losses.npy', model.val_losses)
    np.save('val_accs.npy', model.val_accs)

    # 测试集评估
    test_acc = model.accuracy(X_test, y_test)
    print(f"\n最终测试集准确率: {test_acc:.4f}")

    model.save_weights('best_model.npz')

if __name__ == '__main__':
    main()