import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,accuracy_score,ConfusionMatrixDisplay
import time


def train(device, data_loader, model, optimizer, criterion):
    start = time.time()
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
    iter_time = time.time() - start

    return running_loss, acc, iter_time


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
    return running_loss, val_acc

def grouped_accuracy(device, data_loader, model):
    model.eval()
    out = {0:{'correct':0, 'total':0}, 1:{'correct':0, 'total':0}, 2:{'correct':0, 'total':0}, 3:{'correct':0, 'total':0}}
    preds, labs = [], []
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            _, predicted = torch.max(outputs, 1)
            for pred, lab in zip(predicted, labels):
              preds.append(pred.cpu())
              labs.append(lab.cpu())
              out[lab.item()]['total']  += 1
              if pred == lab:
                out[lab.item()]['correct'] += 1

    conf = ConfusionMatrixDisplay(confusion_matrix(labs, preds), display_labels=list(data_loader.dataset.class_to_idx)).plot(cmap=plt.cm.Greens, xticks_rotation=45)

    return out

def build_optimizer(model_parameters, opt_name, lr, momentum=None, betas=None, weight_decay=1e-4):
    if opt_name == "SGD":
        return torch.optim.SGD(model_parameters, lr=lr, momentum=momentum, weight_decay=weight_decay)

    elif opt_name == "Adam":
        return torch.optim.Adam(model_parameters, lr=lr, betas=betas, weight_decay=weight_decay)

    elif opt_name == "AdamW":
        return torch.optim.AdamW(model_parameters, lr=lr, betas=betas, weight_decay=weight_decay)

    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")


def plot_train(loss, acc, lbl):
	g = plt.figure()
	plt.plot(loss, label='Loss')
	plt.plot(acc, label='Accuracy')
	plt.xlabel("Epochs")
	plt.ylabel(f"Loss/Accuracy")
	plt.title(f"{lbl} Training Curve")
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

