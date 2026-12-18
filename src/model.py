"""EdgeWILD 1D-CNN: a compact temporal convolutional classifier.

Design targets:
  * input  : (60, 512)  = 30 CSI amplitude + 30 phase-difference channels,
             512 samples (2.048 s at 250 Hz)
  * output : 4 logits   (empty / human_walk / human_run / animal)
  * size   : ~132 k parameters -> ~0.5 MB FP32 ONNX, ~0.16 MB INT8
  * runtime: well under 50 ms per window on a single CPU thread

The receptive field after four 2x poolings spans ~ 512/16 = 32 samples
(128 ms) per final neuron with the full window integrated by global
average pooling, which is enough to capture both the fast Doppler ripple
(30-110 Hz) and the slower step-frequency envelope (1-4 Hz).
"""
import torch
import torch.nn as nn

from configs import N_CHANNELS, N_CLASSES


class EdgeWILDNet(nn.Module):
    def __init__(self, in_ch: int = N_CHANNELS, n_classes: int = N_CLASSES,
                 dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_ch, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.MaxPool1d(2),                                   # 512 -> 256

            nn.Conv1d(64, 96, kernel_size=5, padding=2),
            nn.BatchNorm1d(96), nn.ReLU(inplace=True),
            nn.MaxPool1d(2),                                   # 256 -> 128

            nn.Conv1d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.MaxPool1d(2),                                   # 128 -> 64

            nn.Conv1d(128, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96), nn.ReLU(inplace=True),
            nn.MaxPool1d(2),                                   # 64  -> 32
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(96, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = EdgeWILDNet()
    x = torch.randn(2, N_CHANNELS, 512)
    out = m(x)
    print(f"params: {count_parameters(m):,}")
    print(f"input {tuple(x.shape)} -> logits {tuple(out.shape)}")
