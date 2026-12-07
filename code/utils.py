import torch
import matplotlib.pyplot as plt


def train(device, data_loader, model, optimizer, criterion):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in data_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    acc = 100 * correct / total

    return running_loss, acc


def test_model(device, data_loader, model, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_acc = 100 * correct / total
    print(f"Validation Accuracy: {val_acc:.2f}%")
    return running_loss, val_acc


def plot_train_loss(train, lbl):
	g = plt.figure()
	plt.plot(train, label='Train')
	# plt.plot(valid, label='Valid')
	plt.xlabel("Epochs")
	plt.ylabel(f"{lbl} Loss")
	plt.title(f"{lbl} Loss Curve")
	plt.legend()
	plt.show()
     
def plot_train_acc(train, lbl):
	g = plt.figure()
	plt.plot(train, label='Train')
	# plt.plot(valid, label='Valid')
	plt.xlabel("Epochs")
	plt.ylabel(f"{lbl} Accuracy")
	plt.title(f"{lbl} Accuracy Curve")
	plt.legend()
	plt.show()
     
