# Understanding Kernel Functions in Support Vector Machines

**Author:** Nadeem Ashraf  
**Student ID:** 25001181  
**Module:** Machine Learning and Neural Networks  
**Tutor:** Darshan Kakkad  
**Submission Date:** 28 March 2026  
**GitHub:** [https://github.com/Nadeem-says/Machine-Learning-tutorial](https://github.com/Nadeem-says/Machine-Learning-tutorial)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Code Walkthrough](#code-walkthrough)
- [Output Figures](#output-figures)
- [Key Concepts](#key-concepts)
- [Practical Considerations](#practical-considerations)
- [References](#references)

---

## Project Overview

This project is a tutorial demonstration accompanying the written report on **Kernel Functions in Support Vector Machines (SVMs)**. It provides hands-on Python code that visually illustrates:

1. How a **linear SVM** performs on linearly separable data.
2. Why a **linear SVM fails** on non-linear (circular) data.
3. How an **RBF kernel SVM** successfully classifies non-linear data.

The goal is to give an intuitive, visual understanding of why kernel functions are essential in real-world machine learning classification tasks.

---

## Repository Structure

```
Machine-Learning-tutorial/
│
├── svm_kernel_demo.py        # Main Python script
├── README.md                 # This file
│
├── figures/
│   ├── fig1_linear_svm.png           # Figure 1: Linear SVM on separable data
│   ├── fig2_linear_fails.png         # Figure 2: Linear SVM failure on circular data
│   └── fig3_rbf_works.png            # Figure 3: RBF kernel SVM success
│
└── report/
    └── SVM_Kernel_Tutorial_Report.pdf   # Full written report
```

---

## Prerequisites

The following software and libraries are required:

| Requirement     | Version (recommended) |
|----------------|-----------------------|
| Python          | 3.8 or higher         |
| NumPy           | 1.21+                 |
| Matplotlib      | 3.4+                  |
| scikit-learn    | 1.0+                  |

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Nadeem-says/Machine-Learning-tutorial.git
cd Machine-Learning-tutorial
```

### 2. (Optional) Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install numpy matplotlib scikit-learn
```

Or using a requirements file if provided:

```bash
pip install -r requirements.txt
```

---

## Usage

Run the main script from the project root:

```bash
python svm_kernel_demo.py
```

This will generate and display three figures sequentially. To save figures instead of displaying them interactively, the script can be modified to use `plt.savefig()` in place of `plt.show()`.

---

## Code Walkthrough

### Full Script

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.datasets import make_blobs, make_circles

# ── 1. Linearly Separable Dataset ────────────────────────────────────────────
X_linear, y_linear = make_blobs(n_samples=50, centers=2,
                                 random_state=6, cluster_std=1.0)

clf_linear = svm.SVC(kernel='linear')
clf_linear.fit(X_linear, y_linear)

# ── 2. Non-linear Circular Dataset ───────────────────────────────────────────
X_circle, y_circle = make_circles(n_samples=100, factor=0.5,
                                   noise=0.05, random_state=0)

# Linear SVM on circular data (expected to fail)
clf_linear_circle = svm.SVC(kernel='linear')
clf_linear_circle.fit(X_circle, y_circle)

# RBF Kernel SVM on circular data (expected to succeed)
clf_rbf = svm.SVC(kernel='rbf', gamma='auto')
clf_rbf.fit(X_circle, y_circle)

# ── 3. Plotting Helper ────────────────────────────────────────────────────────
def plot_svm(clf, X, y, title):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                         np.linspace(y_min, y_max, 500))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.2)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=50, cmap=plt.cm.coolwarm)
    plt.scatter(clf.support_vectors_[:, 0], clf.support_vectors_[:, 1],
                s=100, facecolors='none', edgecolors='k',
                label='Support Vectors')
    plt.title(title)
    plt.legend()
    plt.show()

# ── 4. Generate Figures ───────────────────────────────────────────────────────
plot_svm(clf_linear,        X_linear, y_linear, "Linear SVM - Linearly Separable Data")
plot_svm(clf_linear_circle, X_circle, y_circle, "Linear SVM - Non-linear Data (Fails)")
plot_svm(clf_rbf,           X_circle, y_circle, "RBF Kernel SVM - Non-linear Data (Works)")
```

### Step-by-Step Explanation

#### Step 1 — Generate Datasets

```python
X_linear, y_linear = make_blobs(n_samples=50, centers=2, random_state=6, cluster_std=1.0)
```
- `make_blobs` creates two distinct Gaussian clusters that can be separated with a straight line.
- `random_state=6` ensures reproducibility.

```python
X_circle, y_circle = make_circles(n_samples=100, factor=0.5, noise=0.05, random_state=0)
```
- `make_circles` creates two concentric rings — an inherently non-linear structure.
- `factor=0.5` controls the radius ratio between the inner and outer ring.
- `noise=0.05` adds slight random perturbation to make the problem realistic.

#### Step 2 — Train the SVMs

```python
clf_linear = svm.SVC(kernel='linear')
clf_linear.fit(X_linear, y_linear)
```
- A **linear SVM** finds a straight-line boundary that maximises the margin between the two blob clusters.

```python
clf_linear_circle = svm.SVC(kernel='linear')
clf_linear_circle.fit(X_circle, y_circle)
```
- The same linear SVM is applied to circular data. Because the boundary is restricted to a line, it cannot correctly wrap around the inner circle — this is the **failure case**.

```python
clf_rbf = svm.SVC(kernel='rbf', gamma='auto')
clf_rbf.fit(X_circle, y_circle)
```
- The **RBF (Radial Basis Function) kernel** SVM implicitly maps the data into a higher-dimensional space, allowing a curved decision boundary to form in the original 2D space.
- `gamma='auto'` sets gamma to `1 / n_features`, a sensible default.

#### Step 3 — Visualise with `plot_svm`

```python
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                     np.linspace(y_min, y_max, 500))
Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
```
- A fine grid is created across the feature space.
- The trained classifier predicts a class for every grid point, building up a colour map of decision regions.

```python
plt.scatter(clf.support_vectors_[:, 0], clf.support_vectors_[:, 1],
            s=100, facecolors='none', edgecolors='k')
```
- Support vectors are highlighted with open black circles — these are the data points that directly define the position of the decision boundary.

---

## Output Figures

| Figure | Description |
|--------|-------------|
| **Figure 1** | Linear SVM correctly separates two blob clusters with a straight boundary and visible support vectors. |
| **Figure 2** | Linear SVM fails on concentric circle data — a straight line cannot capture the circular structure, leading to misclassification. |
| **Figure 3** | RBF kernel SVM succeeds — the curved decision boundary cleanly separates the two rings by leveraging implicit high-dimensional feature mapping. |

---

## Key Concepts

### Support Vector Machine (SVM)
A supervised learning algorithm that finds a **maximum-margin hyperplane** separating two classes. Only the **support vectors** — the closest data points to the boundary — influence its position.

### Kernel Function
A function `K(x, z)` that computes the dot product of two data points in a transformed feature space **without explicitly computing the transformation**. This is known as the **kernel trick**.

### Common Kernels

| Kernel | Formula | Use Case |
|--------|---------|----------|
| Linear | `K(x,z) = xᵀz` | Linearly separable data |
| Polynomial | `K(x,z) = (xᵀz + c)^d` | Smooth curved boundaries |
| RBF / Gaussian | `K(x,z) = exp(−γ‖x−z‖²)` | Complex, non-linear patterns |

### Key Parameters

| Parameter | Role |
|-----------|------|
| `C` | Regularisation — controls the trade-off between margin width and misclassification penalty. Higher C = tighter fit. |
| `gamma` | RBF kernel bandwidth — controls how far the influence of a single training point reaches. Higher gamma = tighter, more complex boundary. |

---

## Practical Considerations

- **Feature Scaling:** SVMs are sensitive to the scale of input features. Always standardise or normalise features before training (e.g., using `sklearn.preprocessing.StandardScaler`).
- **Kernel Selection:** Start with RBF for unknown data distributions; use linear if data is high-dimensional and likely separable.
- **Hyperparameter Tuning:** Use `GridSearchCV` or `RandomizedSearchCV` to find optimal `C` and `gamma` values.
- **Computational Cost:** Kernel SVMs scale poorly with large datasets (O(n²) to O(n³)). Consider linear SVMs or `LinearSVC` for large-scale problems.
- **Overfitting:** A very small `C` or very large `gamma` can cause overfitting. Monitor performance on a held-out validation set.

---

## References

- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273–297.
- scikit-learn.org. (n.d.). Support Vector Machines. Retrieved February 9, 2026, from https://scikit-learn.org/stable/modules/svm.html
- Brownlee, J. (2019). A Gentle Introduction to Support Vector Machines. *Machine Learning Mastery*. Retrieved February 9, 2026, from https://machinelearningmastery.com/svm-implementation-for-machine-learning/
- Raschka, S., & Mirjalili, V. (2017). *Python Machine Learning* (2nd ed.). Packt Publishing.
- Hsu, C.-W., Chang, C.-C., & Lin, C.-J. (2010). A practical guide to support vector classification. Retrieved February 9, 2026, from https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf

---

*This project was created as part of the Machine Learning and Neural Networks module assessment.*
