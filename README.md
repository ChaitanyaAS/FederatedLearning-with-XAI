# Federated Learning and Explainable AI for Fracture Detection

This project demonstrates the implementation of Federated Learning (FL) and various Explainable AI (XAI) techniques for detecting bone fractures from X-ray images. The goal is to build robust and interpretable models while simulating a privacy-preserving distributed training environment.

---

## Key Features & Techniques

### 1. Federated Learning (FL) Implementation

*   **Simulated FL Environment**: The pipeline simulates a federated learning setup involving multiple clients (hospitals) that collaboratively train a global model without sharing their raw data.
*   **Model Architecture**: Utilizes a pre-trained DenseNet121 as the base feature extractor, combined with custom classification heads for binary fracture detection.
*   **Data Distribution**: Implements strategies for splitting data among clients, including unequal (non-IID) distributions to mimic real-world clinical scenarios.
*   **Federated Averaging (FedAvg)**: The core aggregation algorithm used to combine model weights from local client updates into a global model.
*   **Baseline Training**: A centralized baseline model is trained for direct performance comparison against the federated approach.
*   **Global Fine-Tuning**: After federated training rounds, the global model undergoes fine-tuning to further enhance its performance on the aggregated data distribution.
*   **Resumable Training**: Implements checkpointing to save and resume federated training rounds, preventing loss of progress during long runs.
*   **Dependent FL Setup**: A sophisticated approach where the feature extractor of the federated model is initialized with weights from a centrally trained baseline, allowing the custom classification head to be trained federatedly to leverage pre-trained knowledge efficiently.

### 2. Explainable AI (XAI) Methods

The project explores several XAI techniques to understand why the model makes specific predictions, enhancing trust and interpretability crucial for medical applications.

*   **Grad-CAM**: Visualizes class-discriminative regions in the input image by using gradients of the target concept flowing into the final convolutional layer, providing a coarse localization map highlighting important areas.
*   **Grad-CAM++**: An advanced version of Grad-CAM that provides sharper and more reliable heatmaps, particularly useful for localizing multiple instances of an object or providing more accurate spatial information.
*   **Guided Backpropagation**: Generates a high-resolution saliency map by propagating gradients through the network with modified ReLU activations, highlighting specific pixels that positively influence the prediction.
*   **Score-CAM**: A gradient-free technique that generates heatmaps by computing the weighted sum of activations from the last convolutional layer, where weights are determined by the model's output on masked images.
*   **Occlusion Sensitivity**: Identifies crucial image regions by systematically occluding parts of the input and observing the impact on the model's prediction score. Regions causing a significant drop in confidence are considered important.

### 3. Deep Learning Frameworks

*   **TensorFlow / Keras**: The primary framework used for implementing the Federated Learning pipeline and most XAI techniques.
*   **PyTorch (Exploratory)**: Includes a demonstration of implementing Grad-CAM and Grad-CAM++ with a pre-trained ResNet50 model in PyTorch, showcasing the cross-framework applicability of XAI concepts.

---

## Project Structure & Workflow

1.  **Environment Setup**: Installation of necessary dependencies (`kagglehub`, TensorFlow, OpenCV, etc.).
2.  **Dataset Handling**: Downloading the 'fracture-multi-region-x-ray-data' from Kaggle and setting up `ImageDataGenerator` for data augmentation and preprocessing.
3.  **Model Definition**: Development of `build_model` functions for both simple baseline and enhanced federated architectures.
4.  **Training Phases**:
    *   Centralized baseline model training.
    *   Simulated client data splitting.
    *   Multiple rounds of federated training, where clients train local models and a global model is aggregated.
    *   Global model fine-tuning.
5.  **Evaluation**: Assessment of model performance (accuracy, loss) at various stages, including baseline, global federated, and fine-tuned models.
6.  **XAI Application**: Applying and visualizing heatmaps and saliency maps from Grad-CAM, Grad-CAM++, Guided Backpropagation, Score-CAM, and Occlusion Sensitivity on sample X-ray images to interpret model decisions.

---

## Results & Observations

*   The project successfully demonstrates a complete Federated Learning pipeline for medical image analysis.
*   XAI visualizations effectively highlight fracture regions in X-ray images, providing direct insights into the model's decision-making process.
*   The use of global fine-tuning post-federation and initializing with baseline weights shows clear potential for improved accuracy and faster convergence.
*   The structural challenges of balancing non-IID data distribution in FL are explored alongside their direct influence on overall model performance.

---

## Usage

To run this project, ensure you have the necessary dependencies installed:

```bash
pip install tensorflow torch torchvision opencv-python matplotlib pillow kagglehub
