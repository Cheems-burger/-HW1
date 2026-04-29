import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from mlp_model import MLP
from data_loader import load_eurosat

def plot_loss_curves(train_losses, val_losses, save_path='loss_curves.png'):
    plt.figure()
    plt.plot(train_losses, label='Training Loss (with L2)')
    plt.plot(val_losses, label='Validation Loss (CE only)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.show()

def plot_accuracy_curve(val_accs, save_path='accuracy_curve.png'):
    plt.figure()
    plt.plot(val_accs)
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy')
    plt.title('Validation Accuracy Curve')
    plt.grid(True)
    plt.savefig(save_path)
    plt.show()

def visualize_weights(model, save_path='first_layer_weights.png'):
    W1 = model.W1
    hidden = model.hidden_size
    n = min(36, hidden)
    rows = (n + 5) // 6
    cols = 6
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2*rows))
    axes = axes.flatten()
    for i in range(n):
        img = W1[:, i].reshape(64, 64, 3)
        img_min, img_max = img.min(), img.max()
        if img_max - img_min > 1e-8:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = np.zeros_like(img)
        axes[i].imshow(img)
        axes[i].axis('off')
    for i in range(n, len(axes)):
        axes[i].axis('off')
    plt.suptitle('First Layer Filters')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()

def plot_confusion_matrix(model, X, y_true, class_names, save_path='confusion_matrix.png'):
    y_pred = model.predict(X)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))                     
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(xticks_rotation=45, ax=plt.gca())      
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)                  
    plt.show()

def show_misclassified(model, X, y_true, class_names, num=5, save_path='misclassified.png'):
    y_pred = model.predict(X)
    mis = np.where(y_pred != y_true)[0]
    if len(mis) == 0:
        print("No misclassified examples.")
        return
    idx = np.random.choice(mis, min(num, len(mis)), replace=False)
    fig, axes = plt.subplots(1, len(idx), figsize=(3*len(idx), 3))
    if len(idx) == 1:
        axes = [axes]
    for ax, i in zip(axes, idx):
        img = X[i].reshape(64, 64, 3)
        ax.imshow(img)
        ax.set_title(f"True: {class_names[y_true[i]]}\nPred: {class_names[y_pred[i]]}")
        ax.axis('off')
    plt.suptitle('Misclassified Examples')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()

if __name__ == '__main__':
    # 加载测试集和类别名
    _, _, X_test, _, _, y_test, class_names = load_eurosat("./EuroSAT_RGB")
    # 加载模型
    model = MLP(12288, 256, 10, activation='ReLU')
    model.load_weights('best_model.npz')
    
    # 加载训练历史
    train_losses = np.load('train_losses.npy')
    val_losses = np.load('val_losses.npy')
    val_accs = np.load('val_accs.npy')
    
    # 生成所有图表
    plot_loss_curves(train_losses, val_losses)
    plot_accuracy_curve(val_accs)
    visualize_weights(model)
    plot_confusion_matrix(model, X_test, y_test, class_names)
    show_misclassified(model, X_test, y_test, class_names)