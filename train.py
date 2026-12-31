import argparse
import torch
from data import loader
from model import SIZES, build


def run(model, data, loss_fn, device, opt=None):
    model.train(opt is not None)
    loss_sum = correct = total = 0
    with torch.set_grad_enabled(opt is not None):
        for x, y in data:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if opt:
                opt.zero_grad()
                loss.backward()
                opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=SIZES, default="xception")
    p.add_argument("--data", default="faces")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    size = SIZES[a.model]
    train = loader(f"{a.data}/train", size, a.batch, shuffle=True)
    val = loader(f"{a.data}/val", size, a.batch)
    model = build(a.model).to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
    best = 0
    for epoch in range(a.epochs):
        tl, ta = run(model, train, loss_fn, device, opt)
        vl, va = run(model, val, loss_fn, device)
        sched.step()
        print(f"epoch {epoch + 1}: train {tl:.4f}/{ta:.4f}  val {vl:.4f}/{va:.4f}")
        if va > best:
            best = va
            torch.save(model.state_dict(), f"best_{a.model}.pt")
