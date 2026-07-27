# Decision Trees vs. Multilayer Perceptron

## Project Overview
This project involves implementing, evaluating, and comparing two distinct machine learning paradigms—Decision Trees and a Multilayer Perceptron (MLP)—using a subset of the MNIST-784 dataset. The assignment aims to explore model performance, the impact of hyperparameters on overfitting and convergence, and the inherent trade-offs between model interpretability and predictive power.

## Dataset Preparation
The dataset consists of handwritten digits from the MNIST-784 dataset. To optimize for computational efficiency, a balanced subset of 10,000 samples is utilized.

### Data Selection and Preprocessing Steps:
* **Seed Initialization:** You must use a fixed random seed for data selection based on your student number. The formula is `seed = student_number % 200`.
* **Stratification:** Use a stratified shuffle to ensure all 10 digit classes are equally represented in the subset.
* **Image Flattening:** Convert the original 28x28 pixel images into 784-dimensional flat vectors.
* **Normalization:** Scale all pixel intensity values to the range [0, 1] by dividing by 255.

### Dataset Splits:

| Split | Percentage | Sample Size |
| --- | --- | --- |
| **Training Set** | 70% | 7,000 |
| **Validation Set** | 15% | 1,500 |
| **Test Set** | 15% | 1,500 |

## Model 1: Decision Trees
The Decision Tree classifier must be implemented using the `scikit-learn` library. You are required to train and compare two distinct configurations to analyze overfitting.
* **Pre-pruned Tree:** Experiment with the `max_depth` hyperparameter (e.g., depth of 3 or 5) to constrain model complexity.
* **Unconstrained Tree:** Allow the tree to grow indefinitely until all leaf nodes are entirely pure.
* **Analysis:** Report training and validation accuracies for both models and document the observed effects of overfitting.

## Model 2: Multilayer Perceptron (MLP)
The MLP must be implemented using PyTorch. Unlike previous assignments, you are permitted and encouraged to use high-level PyTorch modules (`nn.Sequential`, `nn.Linear`) and automated gradient calculations (`loss.backward()`).
* **Architecture Requirements:** The network must contain at least one hidden layer.
* **Activation Functions:** Experiment with at least two different activation functions (e.g., ReLU, Sigmoid, Softmax, Tanh) and compare their impact on convergence speed and final validation accuracy.
* **Optimization:** Utilize an appropriate multi-class loss function (such as `CrossEntropyLoss`) and an optimizer of your choosing.

## Deliverables and Reporting

### Code Submission (VPL)
* Upload your main `.py` code file(s) to the designated Virtual Programming Lab (VPL).
* Ensure all code for data manipulation, model training, evaluation, and plotting is included and runs sequentially.

### PDF Report (Max 3 Pages)
You must submit a concise, analytical report containing the following elements:
* **Visualizations:** Loss curves for the MLP over training epochs and comprehensive accuracy tables for both models.
* **Conceptual Analysis:** Detailed commentary on the bias-variance tradeoff, overfitting versus underfitting dynamics, and convergence speeds observed during your experiments.
* **Final Evaluation:** Test set performance metrics for both models, strictly reporting Accuracy, Precision, Recall, and F1-score.
* **Model Comparison:** A discussion weighing the interpretability of Decision Trees against the performance capabilities of the Multilayer Perceptron.
