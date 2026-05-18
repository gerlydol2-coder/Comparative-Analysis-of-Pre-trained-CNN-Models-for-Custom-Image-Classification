# 🌾 Comparative Analysis of Pre-trained CNN Models for Custom Image Classification

## 🔗 Google Colab Notebook
[Open in Google Colab](https://colab.research.google.com/drive/1D8F1zfETFMZWb6ooPuuE64na6XlnAs5v?usp=sharing)

---

# 📘 PART 12: Performance Comparison Table

```python
import tensorflow as tf

model = tf.keras.models.load_model(
    "/content/drive/MyDrive/model_name.keras",
    compile=False
)
```

---

# 📊 Performance Comparison Table

| Model | Accuracy | Precision (macro avg) | Recall (macro avg) | F1-Score (macro avg) | ROC AUC |
|---|---|---|---|---|---|
| MobileNetV2 | 0.979038 | 0.986157 | 0.976696 | 0.981047 | 0.998423 |
| ResNet50 | 0.503494 | 0.284215 | 0.340976 | 0.291292 | 0.877710 |
| DenseNet121 | 0.959721 | 0.964294 | 0.952861 | 0.957296 | 0.994964 |

---

# A. Model Performance

## 1. Which pre-trained model achieved the highest accuracy? Why?

Based on the **Test Accuracy** in the comparison table, **MobileNetV2** achieved the highest accuracy (**0.9790**).

This is likely due to its efficient architecture which balances depth and width, making it suitable for a wide range of image recognition tasks while maintaining a relatively small model size and computational cost.

Its:
- inverted residual blocks
- depthwise separable convolutions

are highly effective at extracting features without overfitting on a custom dataset, especially when fine-tuned using transfer learning.

---

## 2. Which model had the lowest performance? What could be the reason?

**ResNet50** had the lowest performance with a **Test Accuracy of 0.5035**.

This is surprisingly low given ResNet's strong benchmark performance.

### 📌 Possible Reasons

### 1. Insufficient Training
ResNet50 is much deeper and more complex than MobileNetV2 and may require:
- more epochs
- different learning rate schedules

to converge effectively.

---

### 2. Dataset Specificity
The ImageNet features learned by ResNet50 may not transfer as effectively to this custom crop dataset compared to MobileNetV2.

---

### 3. Optimization Issues
The:
- learning rate
- optimizer settings

may not have been ideal for ResNet50, leading to suboptimal convergence.

---

## 3. How did loss values compare across models?

### 📊 Test Loss Comparison

- **MobileNetV2**
  - Lowest Test Loss → **0.0891**

- **DenseNet121**
  - Good Test Loss → **0.1774**

- **ResNet50**
  - Highest Test Loss → **1.8077**

The high loss value of ResNet50 aligns with its poor accuracy, indicating difficulty minimizing validation errors.

### ✅ Observation
Lower loss values generally correlated with higher accuracy.

---

# B. Evaluation Metrics

## 4. Why is accuracy not enough to evaluate a model?

Accuracy alone is often insufficient, especially for **imbalanced datasets**.

### 📌 Example
If:
- 95% of samples belong to one class

a model predicting only that class would achieve:
- **95% accuracy**

while completely failing to recognize minority classes.

---

### ✅ Better Metrics Include
- Precision
- Recall
- F1-score
- ROC AUC

These provide a more complete understanding of model behavior.

---

## 5. Which model had the best F1-score? What does it indicate?

**MobileNetV2** achieved the highest **F1-score (0.9810)**.

The F1-score is the harmonic mean of:
- Precision
- Recall

### ✅ Meaning
A high F1-score indicates:
- strong ability to identify true positives
- low false positives
- low false negatives

This means MobileNetV2 achieved balanced classification performance.

---

## 6. How did Precision and Recall differ across models?

### 📌 MobileNetV2
- Precision → **0.9862**
- Recall → **0.9767**

This indicates:
- very low false positives
- very low false negatives

across all classes.

---

### 📌 DenseNet121
- Precision → **0.9643**
- Recall → **0.9529**

Performance remained strong but slightly lower than MobileNetV2.

---

### 📌 ResNet50
- Precision → **0.2842**
- Recall → **0.3410**

This indicates severe classification problems across many classes.

The observed `UndefinedMetricWarning` suggests:
- some classes received no correct predictions
- some classes may not have been predicted at all

---

# C. Confusion Matrix Analysis

## 7. Which classes were frequently misclassified?

Precise identification would require direct confusion matrix visualization.

However, based on the low metrics and warnings for ResNet50, the following classes were heavily misclassified:

- BARLEY
- OATS
- RYE
- amaranth
- foxtail millet
- pearl millet
- quinoa
- rice
- sorghum
- wheat

These classes had:
- precision = 0.00
- recall = 0.00

indicating severe classification failure.

---

## 8. What patterns did you observe in the confusion matrix?

### 📌 MobileNetV2 and DenseNet121
The confusion matrices would likely show:
- strong diagonal elements
- minimal off-diagonal errors

indicating accurate predictions.

Misclassifications would mostly occur between visually similar crop classes.

---

### 📌 ResNet50
The confusion matrix would likely appear:
- scattered
- heavily non-diagonal

indicating widespread misclassification across classes.

This may also suggest prediction bias toward dominant classes.

---

# D. ROC and AUC

## 9. Which model had the highest AUC score?

Based on the ROC AUC values:

| Model | ROC AUC |
|---|---|
| MobileNetV2 | 0.998423 |
| DenseNet121 | 0.994964 |
| ResNet50 | 0.877710 |

### ✅ Highest AUC
**MobileNetV2** achieved the highest ROC AUC score (**0.998423**).

This indicates excellent class separability.

---

## 10. What does AUC tell us about model performance?

AUC measures the model’s ability to distinguish between classes.

### 📌 Interpretation
- **1.0** → perfect classifier
- **0.5** → random guessing

A high AUC means:
- strong discriminative ability
- effective ranking of positive vs negative samples

AUC is especially useful because it:
- handles class imbalance well
- evaluates performance across all thresholds

---

# E. Explainability (Grad-CAM)

## 11. What did Grad-CAM reveal about model decision-making?

Grad-CAM visualizes which image regions influenced CNN predictions.

It helps explain:
- where the model focused
- why a prediction was made

For strong models, heatmaps should highlight:
- meaningful crop textures
- grain structures
- important visual patterns

---

## 12. Did the model focus on relevant image regions?

This requires visual heatmap inspection.

### 📌 Expected Observation

#### MobileNetV2 and DenseNet121
Expected to focus on:
- relevant crop features
- meaningful grain structures
- discriminative textures

---

#### ResNet50
Likely to produce:
- scattered activations
- irrelevant background focus
- weak localization

due to poor classification performance.

---

## 13. Which model produced the most meaningful heatmaps?

Based on overall performance, **MobileNetV2** would likely generate the most meaningful Grad-CAM heatmaps.

### ✅ Reason
Better-performing models typically learn:
- stronger feature representations
- clearer localization patterns
- more interpretable activations

---

# F. Model Comparison & Improvement

## 14. Which model would you recommend for deployment? Why?

### ✅ Recommended Model: MobileNetV2

MobileNetV2 achieved:
- Highest Accuracy → **0.9790**
- Lowest Loss → **0.0891**
- Best F1-score → **0.9810**
- Highest ROC AUC → **0.998423**

---

### ✅ Additional Advantage
MobileNetV2 is computationally efficient, making it ideal for:
- mobile deployment
- real-time inference
- edge devices
- resource-constrained systems

---

## 15. How can you further improve your best-performing model?

Several strategies can further improve MobileNetV2 performance.

---

### ✅ Fine-Tuning
Unfreeze upper layers of the base model and retrain with a small learning rate.

---

### ✅ Data Augmentation
Apply:
- rotation
- shifting
- shearing
- zoom
- brightness changes

to improve generalization.

---

### ✅ Hyperparameter Tuning
Optimize:
- learning rate
- optimizer
- batch size
- dropout rate

using:
- Grid Search
- Random Search

---

### ✅ Larger Dataset
Collect more diverse training data for underrepresented classes.

---

### ✅ Ensemble Methods
Combine:
- MobileNetV2
- DenseNet121

to improve robustness.

---

### ✅ Regularization
Experiment with:
- L1/L2 regularization
- early stopping
- dropout

to reduce overfitting.

---

# G. Real-World Application

## 16. How can your model be applied in real-world scenarios?

This crop image classification system can be applied in:

---

### 🌾 Agriculture
- crop monitoring
- disease detection
- pest identification
- warehouse inventory management

---

### 🏭 Food Industry
- grain sorting
- contamination detection
- quality control

---

### 🌱 Botanical Research
- plant species identification
- biodiversity monitoring
- ecological surveys

---

### 📚 Educational Tools
- crop learning systems
- agricultural training applications

---

## 17. What are the risks of deploying an inaccurate model?

### ⚠️ Financial Losses
Incorrect predictions may cause:
- crop damage
- inefficient treatments
- resource waste

---

### ⚠️ Environmental Impact
Incorrect pesticide or fertilizer application may harm ecosystems.

---

### ⚠️ Reputational Damage
Poor predictions may reduce user trust and damage organizational credibility.

---

### ⚠️ Operational Inefficiency
Inaccurate outputs may lead to poor decision-making.

---

### ⚠️ Safety Risks
Misclassification of harmful crops or substances may create health hazards.

---

## 18. How can this system be integrated into a mobile/web app?

### 📌 Step 1: Model Conversion
Convert the trained Keras model into:
- TensorFlow Lite
- ONNX

for deployment optimization.

---

### 📌 Step 2: Backend API Development
Develop APIs using:
- Flask
- FastAPI
- Django

to handle image inference.

---

### 📌 Step 3: Mobile/Web Integration

#### Mobile Apps
Use:
- TensorFlow Lite Android/iOS libraries

for on-device inference.

---

#### Web Apps
Use:
- React
- Vue
- Angular

for frontend image upload and prediction display.

---

### 📌 Step 4: User Interface Design
Create intuitive interfaces for:
- image upload
- camera capture
- prediction visualization

---

### 📌 Step 5: Cloud Deployment
Deploy APIs to:
- Google Cloud
- AWS
- Azure

for scalability.

---

### 📌 Step 6: Edge Deployment
Deploy TensorFlow Lite models directly on mobile devices for:
- offline prediction
- real-time inference

---

# ✅ Conclusion

This comparative study demonstrated the effectiveness of transfer learning using pre-trained CNN models for custom image classification.

Among all evaluated architectures:
- **MobileNetV2** achieved the best overall performance
- **DenseNet121** also performed strongly
- **ResNet50** struggled significantly on the custom dataset

The integration of:
- Grad-CAM explainability
- ROC AUC evaluation
- precision-recall analysis

provided deeper understanding of model behavior and reliability.

These findings highlight the importance of selecting:
- appropriate architectures
- optimization strategies
- explainability techniques

for successful deployment of AI systems in real-world agricultural applications.
