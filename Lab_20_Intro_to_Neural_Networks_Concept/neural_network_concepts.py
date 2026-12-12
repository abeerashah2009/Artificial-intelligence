from math import exp
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent


def sigmoid(x):
    return 1 / (1 + exp(-x))


def relu(x):
    return max(0, x)


def weighted_sum(inputs, weights, bias):
    return sum(x * w for x, w in zip(inputs, weights)) + bias


def create_diagram():
    input_nodes = [(120, 150), (120, 260), (120, 370)]
    hidden_nodes = [(350, 205), (350, 315)]
    output_nodes = [(580, 260)]

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="500" viewBox="0 0 720 500">',
        '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#64748b"/></marker></defs>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="360" y="35" text-anchor="middle" font-size="23" font-weight="bold" fill="#172554">Three-Layer Neural Network</text>',
    ]

    for x1, y1 in input_nodes:
        for x2, y2 in hidden_nodes:
            parts.append(f'<line x1="{x1+25}" y1="{y1}" x2="{x2-25}" y2="{y2}" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>')

    for x1, y1 in hidden_nodes:
        for x2, y2 in output_nodes:
            parts.append(f'<line x1="{x1+25}" y1="{y1}" x2="{x2-25}" y2="{y2}" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>')

    for i, (x, y) in enumerate(input_nodes, 1):
        parts.append(f'<circle cx="{x}" cy="{y}" r="25" fill="#dbeafe" stroke="#2563eb" stroke-width="2"/>')
        parts.append(f'<text x="{x}" y="{y+5}" text-anchor="middle" font-size="15" fill="#172554">x{i}</text>')

    for i, (x, y) in enumerate(hidden_nodes, 1):
        parts.append(f'<circle cx="{x}" cy="{y}" r="25" fill="#dcfce7" stroke="#16a34a" stroke-width="2"/>')
        parts.append(f'<text x="{x}" y="{y+5}" text-anchor="middle" font-size="15" fill="#14532d">h{i}</text>')

    for x, y in output_nodes:
        parts.append(f'<circle cx="{x}" cy="{y}" r="25" fill="#fef3c7" stroke="#d97706" stroke-width="2"/>')
        parts.append(f'<text x="{x}" y="{y+5}" text-anchor="middle" font-size="15" fill="#78350f">y</text>')

    parts.extend([
        '<text x="120" y="440" text-anchor="middle" font-size="16" fill="#172554">Input layer (3)</text>',
        '<text x="350" y="440" text-anchor="middle" font-size="16" fill="#14532d">Hidden layer (2)</text>',
        '<text x="580" y="440" text-anchor="middle" font-size="16" fill="#78350f">Output layer (1)</text>',
        '</svg>'
    ])

    path = OUTPUT_DIR / "neural_network_diagram.svg"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def main():
    print("===== LAB 20: NEURAL NETWORK CONCEPTS =====")

    inputs = [1.0, 2.0, 3.0]
    weights = [0.5, -0.25, 0.75]
    bias = 0.1
    z = weighted_sum(inputs, weights, bias)

    print(f"Positive weighted sum: {z:.4f}")
    print(f"Sigmoid activation: {sigmoid(z):.4f}")
    print(f"ReLU activation: {relu(z):.4f}")

    negative_z = weighted_sum([-1.0, -2.0, -3.0], weights, bias)
    print(f"\nNegative weighted sum: {negative_z:.4f}")
    print(f"Sigmoid activation: {sigmoid(negative_z):.4f}")
    print(f"ReLU activation: {relu(negative_z):.4f}")

    diagram = create_diagram()
    print("\nArchitecture: 3 input -> 2 hidden -> 1 output")
    print("Neurons: 6")
    print("Connections: 8")
    print(f"Diagram saved: {diagram.name}")

    assert 0 < sigmoid(z) < 1
    assert relu(negative_z) == 0
    assert diagram.exists()

    print("\nTASK CHECK: Sigmoid and ReLU calculations passed")
    print("TASK CHECK: Three-layer network diagram generated")
    print("TASK CHECK: All validation checks passed")


if __name__ == "__main__":
    main()
