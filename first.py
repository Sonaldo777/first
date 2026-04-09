import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class SimpleCNN(nn.Module):
	def __init__(self, num_classes=10):
		super().__init__()
		self.features = nn.Sequential(
			nn.Conv2d(1, 16, kernel_size=3, padding=1),
			nn.ReLU(),
			nn.MaxPool2d(2),
			nn.Conv2d(16, 32, kernel_size=3, padding=1),
			nn.ReLU(),
			nn.MaxPool2d(2),
		)
		self.classifier = nn.Sequential(
			nn.Flatten(),
			nn.Linear(32 * 7 * 7, 128),
			nn.ReLU(),
			nn.Linear(128, num_classes),
		)

	def forward(self, x):
		x = self.features(x)
		x = self.classifier(x)
		return x


def create_dummy_data(num_samples=2048, num_classes=10):
	images = torch.randn(num_samples, 1, 28, 28)
	labels = torch.randint(0, num_classes, (num_samples,))
	dataset = TensorDataset(images, labels)
	return DataLoader(dataset, batch_size=64, shuffle=True)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
	model.train()
	total_loss = 0.0
	correct = 0
	total = 0

	for x, y in dataloader:
		x = x.to(device)
		y = y.to(device)

		optimizer.zero_grad()
		logits = model(x)
		loss = criterion(logits, y)
		loss.backward()
		optimizer.step()

		total_loss += loss.item() * x.size(0)
		pred = logits.argmax(dim=1)
		correct += (pred == y).sum().item()
		total += y.size(0)

	avg_loss = total_loss / total
	acc = correct / total
	return avg_loss, acc


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
	model.eval()
	total_loss = 0.0
	correct = 0
	total = 0

	for x, y in dataloader:
		x = x.to(device)
		y = y.to(device)

		logits = model(x)
		loss = criterion(logits, y)

		total_loss += loss.item() * x.size(0)
		pred = logits.argmax(dim=1)
		correct += (pred == y).sum().item()
		total += y.size(0)

	avg_loss = total_loss / total
	acc = correct / total
	return avg_loss, acc


def main():
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	train_loader = create_dummy_data(4096)
	val_loader = create_dummy_data(1024)

	model = SimpleCNN(num_classes=10).to(device)
	criterion = nn.CrossEntropyLoss()
	optimizer = optim.Adam(model.parameters(), lr=1e-3)

	epochs = 5
	for epoch in range(1, epochs + 1):
		train_loss, train_acc = train_one_epoch(
			model, train_loader, criterion, optimizer, device
		)
		val_loss, val_acc = evaluate(model, val_loader, criterion, device)

		print(
			f"Epoch {epoch}/{epochs} | "
			f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
			f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
		)


if __name__ == "__main__":
	main()
