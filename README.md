# CSE-804 Machine Learning — Programming Assignment #3: Eigenfaces
**Instructor:** Dr. Ali Hassan  
**Topic:** Principal Component Analysis (PCA) & Face Recognition (Eigenfaces)

---

## 📁 Repository Structure

```
eigenfaces_assignment/
│
├── dataset_loader.py          # Data ingestion for LFW cropped grayscale & synthetic OOD samples
├── part_a_pca.py              # Pure-NumPy PCA (Covariance, SVD, Gram Trick) + Verifications & Timing
├── part_b_eigenfaces.py       # Mean face, Eigenfaces visualization, Spectrum, Reconstructions & OOD
├── part_c_classification.py   # Leakage-free CV Pipeline (k-NN, Logistic Regression, RBF-SVM), Sweeps, Uncertainty & Latency
├── part_d_extension.py        # Option 2 (Fisherfaces: PCA+LDA) and Option 4 (Robustness Analysis)
├── main_run_all.py            # End-to-end Python runner generating all plots
├── CSE804_Assignment3_Eigenfaces.ipynb  # Interactive Jupyter Notebook for local / Colab execution
└── README.md                  # Detailed execution and reproduction guide
```

---

## 🚀 How to Run

### Method 1: Using the Interactive Jupyter Notebook (Recommended)
1. Open Jupyter Notebook / JupyterLab or VS Code:
   ```bash
   jupyter notebook CSE804_Assignment3_Eigenfaces.ipynb
   ```
2. Or upload `CSE804_Assignment3_Eigenfaces.ipynb` directly to [Google Colab](https://colab.research.google.com).
3. Execute all cells from top to bottom.

### Method 2: Running the Python Scripts Directly
```bash
python main_run_all.py
```
This executes all experiments sequentially, prints all numerical verifications to the console, and saves all required high-resolution figures:
- `a2_timing_study.png`
- `a3_digits_2d.png` & `a3_digits_3d.png`
- `b1_eigenfaces_visualization.png`
- `b2_spectrum_cumulative_variance.png`
- `b3_face_reconstructions.png` & `b3_mse_psnr_curves.png`
- `b4_ood_reconstructions.png`
- `c4_variance_sweep_accuracy.png`
- `c5_best_model_confusion_matrix.png`
- `c6_cost_tradeoff.png`
- `d_option2_fisherfaces_vs_pca.png`
- `d_option4_robustness.png`

---

## 🔬 Summary of Methodologies

### Part A: PCA from First Principles
1. **Covariance Matrix Eigendecomposition**:
   $$\tilde{X} = X - \mu, \quad S = \frac{1}{N-1}\tilde{X}^\top \tilde{X}, \quad S v_i = \lambda_i v_i$$
2. **Singular Value Decomposition (SVD)**:
   $$\tilde{X} = U \Sigma V^\top \implies S = \frac{1}{N-1}V \Sigma^2 V^\top \implies \lambda_i = \frac{\sigma_i^2}{N-1}$$
3. **Gram-Matrix Trick (Dual / Snapshot Method)**:
   $$K = \tilde{X}\tilde{X}^\top \ (N \times N), \quad K v = \mu v \implies S (\tilde{X}^\top v) = \frac{\mu}{N-1}(\tilde{X}^\top v)$$
   Normalized eigenvector of $S$:
   $$u_i = \frac{\tilde{X}^\top v_i}{\sqrt{\mu_i}} = \frac{\tilde{X}^\top v_i}{\sqrt{(N-1)\lambda_i}}$$
   *When is it cheaper?* When $N \ll d$ (e.g. $N=500, d=4096$). Eigendecomposition of $N \times N$ is $\mathcal{O}(N^3) \approx 1.25 \times 10^8$ operations, whereas $d \times d$ is $\mathcal{O}(d^3) \approx 6.87 \times 10^{10}$ operations (over $500\times$ faster!).

### Part B: Eigenface Analysis
- **Leading Eigenfaces**: Capture global low-frequency patterns: diffuse illumination direction, facial silhouette, ambient intensity.
- **Trailing Eigenfaces**: Capture high-frequency facial features (pupils, smile wrinkles) and sensor noise.
- **Reconstruction Error**:
  $$\text{Theoretical Train MSE}(k) = \frac{1}{d}\sum_{i=k+1}^d \lambda_i$$
  Test MSE is slightly higher due to the empirical generalization gap on unseen face variations.
- **OOD Detection**: Non-face images (cats, digits, textures) cannot be represented by the linear span of human face vectors, producing vastly higher Distance From Face Space (DFFS):
  $$\text{DFFS}(x) = \|x - \hat{x}\|_2^2 = \|(I - U_k U_k^\top)(x - \mu)\|_2^2$$

### Part C: Classification Under Dimensionality Reduction
- **Data-Leakage Prevention**: PCA is refit strictly inside each cross-validation fold using `sklearn.pipeline.Pipeline`.
- **Classifiers Compared**:
  - $k$-Nearest Neighbors ($k$-NN)
  - Logistic Regression (Linear)
  - Support Vector Machine with RBF Kernel (Non-linear)
- **Trade-off**: Discarding low-variance trailing components regularizes the classifier by removing image noise, often improving generalization before performance plateaus.

### Part D: Extensions
- **Option 2 (Fisherfaces)**: Solves the small sample size problem ($d > N$) where within-class scatter $S_W$ is singular by projecting to an intermediate PCA subspace of dimension $N - C$ before applying LDA.
- **Option 4 (Robustness)**: Compares performance under additive Gaussian noise, eye occlusion patches, and global brightness shifts.

### Part E: Critical Reflection
Detailed 1-page societal and scientific reflection citing Buolamwini & Gebru (2018), Raji et al. (2020), and Turk & Pentland (1991).
