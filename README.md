# Visualization of Experimental Results

- **Utility metrics**: each figure contains **three curves**
  - **Client 0**
  - **Client 1**
  - **Global test**: performance evaluated on the global test set \(U_{\text{test}}\), used as a baseline.

- **Privacy metrics**: each figure shows the attack performance on the test data of the attacker (classifier RF).

---

## 1. Model Utility Metrics

### Figure 1: Loss vs FL rounds

![Figure 1: Loss vs FL rounds](./grads/lfw_psMT_gender_race_2_alpha0.0_k5_loss.png)

**Description:**  
The x-axis shows the federated learning rounds; the y-axis shows the cross-entropy loss.  
The three curves compare training progress for Client 0, Client 1, and the global test set \(U_{\text{test}}\), illustrating convergence and stability of the global model under heterogeneous client data.

---

### Figure 2: Accuracy vs FL rounds

![Figure 2: Accuracy vs FL rounds](grads/lfw_psMT_gender_race_2_alpha0.0_k5_accuracy.png)

**Description:**  
The y-axis shows the classification accuracy.  
We compare how the global model performs on the local test data of Client 0, Client 1, and on the global test set. The global curve can be viewed as an overall baseline, while the client curves reflect potential performance gaps caused by data heterogeneity.

---

### Figure 3: Precision vs FL rounds

![Figure 3: Precision vs FL rounds](grads/lfw_psMT_gender_race_2_alpha0.0_k5_precision.png)

**Description:**  
The y-axis shows the macro-averaged precision.  
This figure illustrates how reliable the model is when predicting the positive class on each client and on the global test set. Higher precision means fewer false positives.

---

### Figure 4: Recall vs FL rounds

![Figure 4: Recall vs FL rounds](grads/lfw_psMT_gender_race_2_alpha0.0_k5_recall.png)

**Description:**  
The y-axis shows the macro-averaged recall.  
The curves show how well the model recovers positive samples (i.e., how many true positives are captured) on Client 0, Client 1, and on the global test set.

---

### Figure 5: F1-score vs FL rounds

![Figure 5: F1-score vs FL rounds](grads/lfw_psMT_gender_race_2_alpha0.0_k5_f1-score.png)

**Description:**  
The y-axis shows the macro-averaged F1-score, which combines precision and recall into a single metric.  
This figure provides a holistic view of the classification performance across clients and the global test set over training rounds.

---

## 2. Privacy Metrics

### Figure 6: AUC of the property inference attack vs FL rounds

![Figure 6: AUC of property inference attack vs FL rounds](grads/lfw_psMT_gender_race_2_alpha0.0_k5_privacy_auc.png)

**Description:**  
The x-axis shows FL rounds; the y-axis shows the AUC of the attack model evaluated on its test set.  
A higher AUC means that the attacker can better distinguish between samples with and without the target property, implying stronger privacy leakage.

---

### Figure 7: F1-score of the property inference attack vs FL rounds

![Figure 7: F1-score of property inference attack vs FL rounds](grads/lfw_psMT_gender_race_2_alpha0.0_k5_privacy_f1-score.png)

**Description:**  
The y-axis shows the F1-score of the attack model on its test set.  
This metric summarizes the precision and recall of the property inference attack, reflecting the overall effectiveness of the attack at each federated learning round.

---
