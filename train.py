from torchvision import transforms, models
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
from tqdm import tqdm
from myDataSet import MyDataSet
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pylab as plt
import torch.nn.functional as F
import pandas as pd
import os


CLS = 'safer'
Train_dataset_path = r'data\label\{}\train.csv'.format(CLS)
Val_dataset_path = r'data\label\{}\val.csv'.format(CLS)
Image = r'data\images'

os.environ['TORCH_HOME'] = r'E:\python\models'

data_transforms = {
    'train': transforms.Compose([
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=45),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}


class Classifier(nn.Module):
    def __init__(self):
        super(Classifier, self).__init__()
        self.resnet18 = models.resnet18(pretrained=True)

        # for param in self.resnet50.parameters():
        #     param.requires_grad = False

        in_features = self.resnet18.fc.in_features
        self.resnet18.fc = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.ReLU(),  # ReLU 激活
            nn.Dropout(p=0.3),  # Dropout 防止过拟合
            nn.Linear(1024, 2),
        )

    def forward(self, x):
        x = self.resnet18(x)
        return F.log_softmax(x, dim=1)


def accuracy(output, target):
    pred = output.argmax(dim=1, keepdim=True)
    corrects = pred.eq(target.view_as(pred)).sum().item()
    return corrects


def show(num_epochs, loss_hist, metric_hist):
    plt.figure()
    plt.title("Train-Val Loss")
    plt.plot(range(1, num_epochs + 2), loss_hist["train"], label="train")
    plt.plot(range(1, num_epochs + 2), loss_hist["val"], label="val")
    plt.ylabel("Loss")
    plt.xlabel("Training Epochs")
    plt.legend()
    plt.savefig("train_val_loss.png", dpi=300)  # 修改文件名
    plt.close()

    plt.figure()
    plt.title("Train-Val Accuracy")
    plt.plot(range(1, num_epochs + 2), metric_hist["train"], label="train")
    plt.plot(range(1, num_epochs + 2), metric_hist["val"], label="val")
    plt.ylabel("Accuracy")
    plt.xlabel("Training Epochs")
    plt.legend()
    plt.savefig("train_val_accuracy.png", dpi=300)
    plt.close()


if __name__ == '__main__':
    batch_size = 32
    train_dataset = MyDataSet(Image, Train_dataset_path, transform=data_transforms['train'])
    val_dataset = MyDataSet(Image, Val_dataset_path, transform=data_transforms['val'])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = Classifier()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")  # 显示是否使用GPU训练
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    lr_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)

    loss_history = {"train": [], "val": []}

    metric_history = {"train": [], "val": []}

    best_loss = float('inf')

    log_df = pd.DataFrame(columns=['Epoch', 'Train Loss', 'Train Accuracy', 'Validation Loss', 'Validation Accuracy'])

    patience = 20
    counter = 0
    best_val_loss = float('inf')

    num_epochs = 100
    for epoch in range(num_epochs):
        print(f'Epoch [{epoch}/{num_epochs}]')

        model.train()
        train_loss = 0.0
        train_acc = 0.0
        for images, labels in tqdm(train_loader, desc="Training", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            train_loss += loss.item()
            torch.save(model.state_dict(), f'checkpoints/{epoch}.pth')
            if loss < best_loss:
                best_loss = loss
                torch.save(model.state_dict(), 'checkpoints/best_model.pth')

            loss.backward()
            optimizer.step()
            acc = accuracy(outputs, labels)
            train_acc += acc

        train_loss /= len(train_dataset)
        train_acc /= len(train_dataset)
        loss_history["train"].append(train_loss)
        metric_history["train"].append(train_acc)
        print(f'Train Loss: {train_loss:.4f}; Accuracy: {train_acc:.4f}')

        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            val_acc = 0.0
            for images, labels in tqdm(val_loader, desc="Validation", leave=False):
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                acc = accuracy(outputs, labels)
                val_loss += loss.item()
                val_acc += acc
        val_loss /= len(val_dataset)
        val_acc /= len(val_dataset)
        loss_history["val"].append(val_loss)
        metric_history["val"].append(val_acc)
        print(f'Validation Loss: {val_loss:.4f}; Accuracy: {val_acc:.4f}')

        log_df.loc[len(log_df)] = [epoch, train_loss, train_acc, val_loss, val_acc]

        log_df.to_excel("training_log.xlsx", index=False)

        lr_scheduler.step(val_loss)
        print(f"Current learning rate: {optimizer.param_groups[0]['lr']}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping!")
                break

        show(epoch, loss_history, metric_history)