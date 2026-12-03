import torch
import torch.nn as nn

from cs336_basics.nn_utils import cross_entropy


# mixed_precision_accumulation
s = torch.tensor(0,dtype=torch.float32)
for i in range(1000):
    s += torch.tensor(0.01,dtype=torch.float32)
print(s)

s = torch.tensor(0,dtype=torch.float16)
for i in range(1000):
    s += torch.tensor(0.01,dtype=torch.float16)
print(s)

s = torch.tensor(0,dtype=torch.float32)
for i in range(1000):
    s += torch.tensor(0.01,dtype=torch.float16)
print(s)

s = torch.tensor(0,dtype=torch.float32)
for i in range(1000):
    x = torch.tensor(0.01,dtype=torch.float16)
    s += x.type(torch.float32)
print(s)

# benchmark mixed precision

class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.ln(x)
        x = self.fc2(x)
        return x
model = ToyModel(10, 5)
x = torch.randn(10, 10)
model.to("cuda")
x = x.to("cuda")
dtype = torch.torch.bfloat16


with torch.autocast(device_type="cuda", dtype=dtype):
    for name, params in model.named_parameters():
        print(name, params.dtype)
    print("fc1 output dtype", model.fc1(x).dtype)
    print("ln output dtype", model.ln(model.fc1(x)).dtype)
    print("fc2 output dtype", model.fc2(model.ln(model.fc1(x))).dtype)
    print("relu output dtype", model.relu(model.fc2(model.ln(model.fc1(x)))).dtype)

    loss = cross_entropy(model(x), torch.randint(0, 5, (10,)).to("cuda"))
    print("loss dtype", loss.dtype)
    loss.backward()

    print("Gradients:")
    print(f"- model.fc1.weight.grad.dtype: {model.fc1.weight.grad.dtype}")
    print(f"- model.ln.weight.grad.dtype: {model.ln.weight.grad.dtype}")
    print(f"- model.fc2.weight.grad.dtype: {model.fc2.weight.grad.dtype}")
    print(f"- model.ln.bias.grad.dtype: {model.ln.bias.grad.dtype}")



