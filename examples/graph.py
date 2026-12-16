"""The four-node example from Figure 2 and a distance-only learning exercise."""
import heapq
import math
import torch
from strider import GraphShortcuts, readout


def distances(extra):
    """One Dijkstra run per start. Two nonnegative surcharges vary edge weights."""
    edges = [[(1, 2 + extra[0]), (2, 6)], [(2, 1)], [(3, 3 + extra[1])], [(0, 4)]]
    rows = []
    for start in range(len(edges)):
        dist = [math.inf] * len(edges)
        dist[start] = 0
        queue = [(0, start)]
        while queue:
            cost, i = heapq.heappop(queue)
            if cost > dist[i]:
                continue
            for j, weight in edges[i]:
                new = cost + weight
                if new < dist[j]:
                    dist[j] = new
                    heapq.heappush(queue, (new, j))
        rows.append(dist)
    return torch.tensor(rows, dtype=torch.float32)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    matrix = distances([0.0, 0.0])
    queries = torch.tensor([[0, math.inf, math.inf, math.inf],
                            [0, math.inf, 2, math.inf]])
    print("Exact arrivals:", readout(queries, matrix).tolist())
    # Only final distances enter the objective. Costs of 50 disable unused starts.
    zones = torch.rand(512, 2) * 3
    boundaries = torch.full((512, 4), 50.0)
    starts = torch.rand(512, 4).argsort(-1)[:, :2]
    boundaries.scatter_(1, starts, 5 * torch.rand(512, 2))
    labels = readout(boundaries, torch.stack([distances(z) for z in zones.tolist()]))
    model = GraphShortcuts(4, 2, bases=8, rank=2, init_cost=6)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

    @torch.no_grad()
    def error():
        return (model(boundaries[448:], zones[448:]) - labels[448:]).abs().mean().item()

    before = error()
    for _ in range(300):
        i = torch.randint(448, (64,))
        loss = (model(boundaries[i], zones[i]) - labels[i]).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    print(f"Held-out MAE on the toy task: {before:.3f} -> {error():.3f}")

    # Attribute destination D to its most influential start.
    boundary = torch.tensor([[0., 50., 2., 50.]], requires_grad=True)
    tables = model.tables(torch.zeros(1, 2))
    arrival = model.query(boundary, tables)
    gradient, = torch.autograd.grad(arrival[0, 3], boundary)
    print("Learned source for D:", "ABCD"[gradient.argmax().item()])


if __name__ == "__main__":
    main()
