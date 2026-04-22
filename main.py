# main.py

from train import train_model
from utils import calculate_sparsity, evaluate, plot_gates

lambdas = [1e-5, 1e-4, 1e-3]

results = []

for lam in lambdas:
    print(f"\n===== Training with lambda = {lam} =====")

    model, test_loader = train_model(lambda_sparse=lam, epochs=5)

    sparsity = calculate_sparsity(model)
    accuracy = evaluate(model, test_loader, "cuda" if __import__('torch').cuda.is_available() else "cpu")

    print(f"Lambda: {lam}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Sparsity: {sparsity:.2f}%")

    results.append((lam, accuracy, sparsity))

    # Plot only for best model (optional)
    plot_gates(model)


print("\n===== FINAL RESULTS =====")
for r in results:
    print(f"Lambda: {r[0]} | Accuracy: {r[1]:.2f}% | Sparsity: {r[2]:.2f}%")