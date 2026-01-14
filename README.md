# Hybrid MiniLM Transformer–DNN System for Multi-Output Customer Service Text Classification

This study focuses on the automated understanding of customer service conversations by analyzing textual queries and identifying both the underlying intent and the broader category to which each query belongs. The work is motivated by the practical need to reduce manual effort in customer support systems while improving routing accuracy and response efficiency. Rather than relying on a single modeling technique, the study adopts a layered and empirical approach that combines linguistic preprocessing, semantic representation learning, statistical balancing methods, classical machine learning, and neural feature learning.

The workflow begins with rigorous text normalization using Natural Language Toolkit (NLTK), including tokenization, stopword removal, lemmatization, and consolidation of multiple text fields into a unified semantic input. To capture contextual meaning beyond surface-level word frequency, transformer-based embeddings are generated using the MiniLM model from the Hugging Face ecosystem, with mean pooling applied to obtain fixed-length sentence representations. These embeddings serve as the foundational feature space for all downstream experiments.

Given the presence of class imbalance in both intent and category labels, the study applies the Synthetic Minority Over-sampling Technique (SMOTE) independently for each target variable. This ensures that minority classes are adequately represented during learning and that model performance is not biased toward dominant classes. On the balanced feature sets, multiple classical machine learning algorithms are evaluated, including Decision Tree Classifier, Gaussian Naive Bayes, and K-Nearest Neighbors, providing comparative baselines for both targets.

To further refine the semantic representations, a deep neural network is trained as a feature selector on top of the MiniLM embeddings. This dense network learns task-specific abstractions, and intermediate-layer activations are extracted as compact, discriminative features. These learned features are then used as input to a final K-Nearest Neighbors classifier, forming a hybrid inference strategy that combines deep representation learning with distance-based decision making.

Overall, this study emphasizes a structured and reproducible workflow, where each algorithmic choice is justified by its role in the pipeline: NLTK for linguistic normalization, MiniLM for contextual embedding, SMOTE for data balancing, Decision Trees, Naive Bayes, and KNN for baseline evaluation, and a Dense Neural Network for feature learning. The resulting system demonstrates how integrating transformer models with traditional machine learning and neural feature extraction can lead to a robust and interpretable solution for multi-target text classification.

---

## 1. Data Ingestion

* Load training and testing datasets from CSV files.
* Maintain raw data integrity before preprocessing.
* Separate training and inference pipelines while reusing shared logic.

---

## 2. Text Preprocessing

The preprocessing stage standardizes and cleans raw textual data using NLTK.

### Steps:

* Convert text to lowercase
* Tokenize sentences into words
* Remove stopwords
* Lemmatize tokens using WordNet
* Filter non-alphanumeric tokens

### Design Decisions:

* All text columns are processed independently.
* Cleaned columns are stored with a `processed_` prefix.
* Multiple processed text columns are merged into a single semantic string per record.

### Output:

* `X`: List of cleaned text inputs
* `Y_dict`: Dictionary of encoded target labels (`intent`, `category`)

---

## 3. Label Encoding & Management

* Each target variable is encoded using `LabelEncoder`.
* Encoders are stored for inverse transformation during inference.
* Separate label mappings are maintained for intent and category.

---

## 4. Exploratory Data Analysis (EDA)

EDA is performed to understand both linguistic patterns and label distributions.

### Analysis Includes:

* Class distribution plots for each target
* WordCloud visualization
* Top frequent words
* Document length distribution
* POS tag frequency analysis
* Bigram frequency analysis

This step validates data quality and highlights imbalance and vocabulary trends.

---

## 5. Feature Extraction (Transformer-Based)

* Semantic features are extracted using MiniLM (`microsoft/MiniLM-L12-H384-uncased`).
* Hugging Face Transformers with PyTorch backend are used.
* Mean pooling is applied across token embeddings.
* Batch processing with progress tracking is enabled.
* Extracted embeddings are cached to disk for reuse.

### Output:

* Dense numerical feature vectors representing semantic meaning of text.

---

## 6. Class Imbalance Handling

* SMOTE (Synthetic Minority Over-sampling Technique) is applied.
* Balancing is performed separately for each target variable.
* Ensures equal representation of minority classes.

---

## 7. Baseline Machine Learning Models

For each target (`intent`, `category`), the following models are trained independently:

* Decision Tree Classifier
* Naive Bayes Classifier
* K-Nearest Neighbors (KNN)

### Training Strategy:

* Stratified train-test split
* Model persistence using `joblib`
* Automatic loading of saved models if available

---

## 8. Model Evaluation

* Custom metrics calculator is used for evaluation.
* Metrics are computed independently for each target.
* Supports:

  * Overall classifier comparison
  * Class-wise performance analysis

---

## 9. Deep Neural Network Feature Selector

A fully connected neural network is trained to refine transformer embeddings.

### Architecture:

* Input: MiniLM embeddings
* Dense layers: 512 → 256 → **128 (feature layer)** → 64
* Activation: ReLU
* Output: Softmax

### Purpose:

* Learn task-specific semantic representations
* Extract mid-level features from the 128-unit feature layer

Trained models, extracted features, and training history are saved for reuse.

---

## 10. Final Classification Layer

* Features extracted from the DNN are used as input to a KNN classifier.
* This creates a hybrid pipeline:

  * Transformer embeddings for semantic understanding
  * DNN for feature refinement
  * KNN for final prediction

---

## 11. Inference Pipeline

For unseen test data:

1. Apply the same preprocessing steps
2. Generate MiniLM embeddings
3. Pass embeddings through trained DNN feature extractor
4. Predict using final KNN models
5. Inverse-transform encoded labels to original classes

### Output:

* `Predicted_intent`
* `Predicted_category`

---

## 12. Key Characteristics of the Workflow

* Modular and reusable components
* Multi-target classification support
* Hybrid modeling strategy (Transformer + DNN + ML)
* Efficient caching and model persistence
* Clear separation between training and inference

This workflow reflects a production-oriented NLP system design rather than an experimental prototype.
