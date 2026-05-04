import torch
import torch.nn as nn
from config import INPUT_SIZE, HIDDEN_SIZE, NUM_LSTM_LAYERS, NUM_CLASSES, DROPOUT


class ActionRecognizer(nn.Module):
    def __init__(self, input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE,
                 num_layers=NUM_LSTM_LAYERS, num_classes=NUM_CLASSES,
                 dropout=DROPOUT):
        super(ActionRecognizer, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        output = self.classifier(context)
        return output

    def predict(self, x):
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=-1)
            pred = torch.argmax(probs, dim=-1)
            conf = torch.max(probs, dim=-1)[0]
        return pred, conf


class ActionDataset(torch.utils.data.Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def build_model(input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE,
                num_layers=NUM_LSTM_LAYERS, num_classes=NUM_CLASSES,
                dropout=DROPOUT, device="cpu"):
    model = ActionRecognizer(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_classes=num_classes,
        dropout=dropout,
    )
    return model.to(device)


def load_model(model_path, device="cpu"):
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    model = build_model(
        input_size=config.get("input_size", INPUT_SIZE),
        hidden_size=config.get("hidden_size", HIDDEN_SIZE),
        num_layers=config.get("num_layers", NUM_LSTM_LAYERS),
        num_classes=config.get("num_classes", NUM_CLASSES),
        dropout=config.get("dropout", DROPOUT),
        device=device,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model
