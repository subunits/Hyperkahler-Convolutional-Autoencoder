# Hyperkähler Convolutional Autoencoder

This repository contains a **Quaternion Convolutional Autoencoder** built with PyTorch, inspired by Hyperkähler manifold geometry.

---

## 🧩 Overview

- Quaternion-valued convolution layers (`QuaternionConv2d`, `QuaternionConvTranspose2d`)
- Quaternion nonlinearities (`QuaternionModReLU`)
- A **Hyperkähler-inspired regularizer** encouraging balanced imaginary components and stable quaternion norms.
- Fully working **MNIST training loop**

The model compresses quaternion-valued image representations into latent quaternionic feature maps and reconstructs them.

---

## 🧮 Key Structures

| Component | Description |
|------------|--------------|
| QuaternionConv2d | Performs Hamilton product convolution between quaternion weights and inputs. |
| QuaternionModReLU | Nonlinearity operating on quaternion norms. |
| HyperkahlerConvAE | Autoencoder architecture composed of quaternion convolutional layers. |
| hyperkahler_regularizer | Encourages isotropic imaginary components. |

---

## 🚀 Usage

### 1. Requirements

```bash
pip install torch torchvision
```

### 2. Train the Model

```bash
python hyperkahler_qcnn.py
```

This will:
- Download MNIST
- Train the model for 3 epochs
- Save weights to `hyperkahler_conv.pt`

### 3. Model Output

- Reconstructed quaternion-valued images
- Latent quaternion tensor `z` representing Hyperkähler-inspired manifold embeddings

---

## 📘 Theoretical Note

Hyperkähler manifolds possess three complex structures \(I, J, K\) satisfying quaternionic relations.
This model mimics that behavior by embedding quaternion-valued features and enforcing approximate balance across imaginary components.

---

## 🧠 Future Work

- Add learnable `I, J, K` operators for explicit quaternionic complex structures
- Integrate quaternionic transformer attention
- Visualize quaternionic latent space curvature

---

## 📂 Files

- `hyperkahler_qcnn.py` — Model code
- `README.md` — This documentation

---

© 2025 — Quaternionic Hyperkähler AI Prototype
