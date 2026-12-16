"""Run causal training, suffix alignment and incremental generation on a byte pattern."""
import torch
from torch.nn import functional as F
from strider import Strider, StriderConfig, alignment_loss


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = Strider(StriderConfig.tiny())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    pattern = torch.tensor(list(b"ABCD"))
    offsets = torch.arange(4)[:, None]
    stream = pattern[(torch.arange(33) + offsets) % len(pattern)]
    x, y = stream[:, :-1], stream[:, 1:]
    for step in range(80):
        delta = torch.randint(64 * x.size(1), (x.size(0),))
        if step < 72:
            logits = model(x, delta=delta)
            loss = F.cross_entropy(logits.transpose(1, 2), y)
        else:
            loss = alignment_loss(model, x, y, (8, 16, 24)[step % 3], delta=delta)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
    model.eval()
    prompt = torch.tensor([list(b"ABCDAB")])
    logits, state = model.prefill(prompt)
    continuation = []
    for position in range(prompt.size(1), prompt.size(1) + 12):
        token = logits.argmax(-1)
        continuation.append(token.item())
        logits, state = model.decode_step(token, position, state)
    print("Prompt:", bytes(prompt[0].tolist()))
    print("Continuation:", bytes(continuation))
    print("State bytes per sequence:", state.numel() * state.element_size())


if __name__ == "__main__":
    main()
