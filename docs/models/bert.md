---
# For reference on model card metadata, see the spec: https://github.com/huggingface/hub-docs/blob/main/modelcard.md?plain=1
# Doc / guide: https://huggingface.co/docs/hub/model-cards
{{ card_data }}
---

# Model Card for BERT-base-uncased

<!-- Provide a quick summary of what the model is/does. -->

This model is a Transformer-based text classification model built upon Google's BERT-base-uncased architecture fine-tuned to automatically classify news articles by predicting both their main category and corresponding subcategory based on their textual content.


## Model Details

### Model Description

<!-- Provide a longer summary of what this model is. -->

The model is based on Google's BERT-base-uncased architecture, a pre-trained Transformer encoder designed to understand the contextual relationships between words in a text.

It is fine-tuned for hierarchical news classification using two separate classification heads: one predicts the main news category (category_level_1), while the other predicts the corresponding subcategory (category_level_2).

This architecture enables the model to leverage contextual language representations learned during pre-training while adapting them to the specific task of news categorization.

- **Developed by:** Napoli Fabian
- **Model type:** Transformer
- **Language(s) (NLP):** English
- **License:** Not specified
- **Finetuned from model [optional]:** google-bert/bert-base-uncased

### Model Sources

- **Paper:** [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)

## Uses

### Direct Use

The model is designed to automatically classify English-language news articles by predicting their main category and corresponding subcategory. Given an article as input, it produces predictions for both levels of the category hierarchy.

It can be used as a standalone text classification component to support the organization of news content, making it easier to group articles and retrieve information based on their topics.

### Downstream Use

The model can be integrated into a larger news management system through an API, where its predictions can be used by other application components to organize and manage news content.

The predicted categories can support downstream functionalities such as news filtering, content grouping and the delivery of relevant articles based on users' interests. In this way the model acts as a component within a broader news platform rather than as an independent application.

### Out-of-Scope Use

The model is intended exclusively for news categorization and should not be used for tasks such as fake news detection, sentiment analysis, or assessing the credibility and factual accuracy of news articles.

It should not be used to make decisions based solely on its predictions, as classification results may not always be accurate. The model is designed to work with English-language news articles and may produce unreliable results when applied to other languages or text domains that differ significantly from its training data.

## Bias, Risks, and Limitations

The model's performance depends heavily on the quality, diversity, and distribution of the dataset. If certain topics or categories are overrepresented, the model may develop a bias towards them, potentially leading to less accurate predictions for underrepresented categories.

Another limitation concerns the evolution of language and news content over time. New terms, expressions, and emerging topics may not be adequately represented in the training data. As a result, the model may become less effective when processing articles about unfamiliar topics or changes in news terminology.

Furthermore, the model processes text within a predefined maximum sequence length. Since longer articles may exceed this limit, some content may be truncated during tokenization, potentially removing information relevant to the classification task.

Finally, the model is fine-tuned exclusively on English-language news articles. Its predictions may therefore be unreliable when processing texts in other languages or domains that differ significantly from the training data.

### Recommendations

The model should be periodically monitored using representative and up-to-date data to identify potential biases and changes in classification performance. Particular attention should be given to underrepresented categories and to cases where different categories share similar topics.

To maintain reliable performance over time, the training dataset should be regularly updated with new articles, emerging topics, and evolving terminology. Fine-tuning the model again when significant changes in news content or vocabulary occur can help reduce the impact of domain shift.

The model should only be used with English-language news articles and for its intended purpose of news categorization. Its predictions should be treated as classification suggestions rather than definitive assessments, especially when used in applications where incorrect categorization could have significant consequences.

## How to Get Started with the Model

To use the model, make sure that the required dependencies are installed and that the fine-tuned BERT model, tokenizer, and label mappings are available in their respective directories.

The model can be used directly from the command line by providing the model type, the news title, and its content:

```bash
python src/models/inference.py \
    --model-type "bert_uncased" \
    --title "Example news article title" \
    --content "Example news article content..."
```

The script preprocesses the input text and uses the BERT tokenizer to convert it into token IDs and attention masks: these are passed to the fine-tuned BERT model, which generates predictions for the main news category and its corresponding subcategory,Then the predictions are decoded into their original labels and displayed in the terminal.

The model can also be accessed through a web application powered by FastAPI, which provides a graphical interface for submitting news articles and obtaining their predicted categories.

To start the application locally, run the following command from the project's root directory:

```bash
python -m uvicorn news_categorization.api.app:app --reload
```

Once the server is running, the graphical interface is available at:

[http://127.0.0.1:8000/ui](http://127.0.0.1:8000/ui)

From the interface, users can enter a news article's title and content, select BERT as the classification model, and submit the text to receive the predicted main category and corresponding subcategory.

**Application interface:**

<p align="center">
    <img src="asset/ui_api.png" alt="FastAPI application interface for news classification" width="750">
    <br>
    <em>Figure 1. FastAPI interface for model usage.</em>
</p>

## Training Details

### Training Data

<!-- This should link to a Dataset Card, perhaps with a short stub of information on what the training data is all about as well as documentation related to data pre-processing or additional filtering. -->

The model was trained using the **MN-DS (Multilabeled News Dataset)**, introduced by Alina Petukhova and Nuno Fachada in their paper *"MN-DS: A Multilabeled News Dataset for News Articles Hierarchical Classification"*.

The dataset contains 10,917 English-language news articles published between January and December 2019, collected from 215 different media sources. It was created using articles from the NELA-GT-2019 dataset and manually annotated according to the IPTC NewsCodes Media Topic taxonomy.

Each article was assigned a category at two hierarchical levels: 17 general categories at Level 1 and 109 more specific categories at Level 2. The annotation process involved examining the articles and their content to identify the most appropriate topic, assigning each article to a single Level 2 category within the taxonomy. The corresponding Level 1 category represents its broader classification.


**Original paper:** [MN-DS: A Multilabeled News Dataset for News Articles Hierarchical Classification](https://arxiv.org/abs/2212.12061)

**Dataset source:** [MN-DS on Zenodo](https://zenodo.org/records/7394851)

### Training Procedure

<!-- This relates heavily to the Technical Specifications. Content here should link to that section when it is relevant to the training procedure. -->

#### Preprocessing

The preprocessing pipeline handles news titles and article contents separately before passing them to the BERT tokenizer: first, missing values in both fields are replaced with empty strings, and all values are converted to strings. The title and content are then provided as a pair of input sequences to the tokenizer associated with the `bert-base-uncased` model.

The tokenizer applies the following operations:

- **Lowercasing:** Converts text to lowercase, consistently with the uncased BERT architecture.
- **WordPiece tokenization:** Splits text into subword units, allowing the model to handle words that are not present as complete vocabulary entries.
- **Special token insertion:** Adds the special tokens required by BERT to distinguish the title and content sequences.
- **Token ID conversion:** Maps each token to its corresponding numerical identifier in the BERT vocabulary.
- **Sequence truncation:** Limits the total input length to 256 tokens. When truncation is required, only the second sequence (article content) is truncated, preserving the title.
- **Padding:** Pads shorter sequences to the maximum length of 256 tokens.
- **Attention mask generation:** Produces a binary mask to distinguish actual tokens from padding tokens.
- **Token type ID generation:** Identifies the segments corresponding to the title and article content.

The resulting inputs consist of three tensors: `input_ids`, `attention_mask`, and `token_type_ids`. These are passed to the BERT encoder, whose pooled output representation is subsequently processed by two separate classification heads to predict the main category (`category_level_1`) and the corresponding subcategory (`category_level_2`).

During training, the target labels are also converted into integer indices, with separate mappings for the two classification levels. Class weights are calculated from the training label distributions to account for potential class imbalance.


#### Training Hyperparameters

- **Training regime:** FP32 (full precision)
- **Pretrained model:** `bert-base-uncased`
- **Maximum sequence length (`max_length`):** 256 tokens
- **Batch size:** 16
- **Number of epochs:** 5
- **Optimizer:** AdamW
- **Learning rate:** 0.00002 (2e-5)
- **Weight decay:** 0.01
- **Dropout:** 0.2
- **Loss function:** Cross-Entropy Loss
- **Label smoothing (Level 1):** 0.0
- **Label smoothing (Level 2):** 0.05
- **Loss weight (Level 1):** 1.0
- **Loss weight (Level 2):** 1.0
- **Class weighting:** Enabled (`use_class_weights: true`)
- **Random state:** 42

#### Speeds, Sizes, Times [optional]

<!-- This section provides information about throughput, start/end time, checkpoint size if relevant, etc. -->

| Metric | Value |
| :--- | :--- |
| **Evaluation duration** | `1.0 h` |
| **Test samples (`evaluation.n_test_samples`)** | `2,184` examples |
| **Train samples (`train.n_train_samples`)** | `8,733` examples |

## Evaluation

<!-- This section describes the evaluation protocols and provides the results. -->

### Testing Data, Factors & Metrics

#### Testing Data

<!-- This should link to a Dataset Card if possible. -->

The test data comes from the train-test split performed during the preprocessing stage. It consists of a portion of the original dataset that was set aside and not used during model training.

This set is used to evaluate the model's performance on previously unseen news articles, giving an indication of how well it can generalize to new data.

The test set preserves the original category distribution through stratified sampling based on `category_level_2`.

## Factors

### Relevant Factors

Several factors may influence the model's classification performance, particularly the semantic and lexical relationships between categories. At the main category level, news topics are generally characterized by relatively distinct vocabularies and terminology. For example, categories such as *Weather*, *Sports*, *Politics*, and *Religion* tend to involve different sets of terms, making them relatively easier to distinguish.

However, classification becomes more challenging at the subcategory level, where a larger number of more specific topics may share common terminology and similar linguistic patterns. As a result, articles belonging to different subcategories may contain overlapping vocabulary, making it more difficult for the model to identify the correct label. This is particularly relevant for the Logistic Regression model, which relies on TF-IDF representations of the article titles and contents.

### Evaluation Factors

The model's evaluation focuses on analyzing classification performance and prediction errors at both the main category and subcategory levels. Confusion matrices and evaluation metrics, including Accuracy, Precision, Recall, and F1-score, are used to examine the model's predictions and identify the categories and subcategories that are more frequently misclassified.

This analysis helps highlight which topics are more difficult to distinguish and provides insights into potential weaknesses of the classification model. The resulting observations can then support the identification of possible improvements to the model and its classification performance. 

The evaluation considers the hierarchical structure of the dataset, which is organized into two classification levels.

Each news article is assigned a main category (Level 1) and a corresponding, more specific subcategory (Level 2). For example, an article about bodybuilding may belong to the broader *Sports* category and the more specific *Bodybuilding* subcategory.

This structure allows the model's performance to be evaluated at both levels, providing insights into its ability to identify general topics as well as more specific subjects within each category.

#### Metrics

<!-- These are the evaluation metrics being used, ideally with a description of why. -->

The model is evaluated using Accuracy, Recall, and F1-score, considering both classification levels separately and their combination.
#### Level-wise Metrics

Accuracy, Recall, and F1-score are calculated independently for Level 1 and Level 2 predictions.

- **Accuracy:** Measures the proportion of correctly classified articles over the total number of articles.
- **Recall:** Measures the model's ability to correctly identify articles belonging to each category. Both Macro and Weighted Recall are considered.
- **F1-score:** Measures the balance between Precision and Recall. Both Macro and Weighted F1-score are used.

Macro averaging assigns equal importance to every category, regardless of its frequency, while Weighted averaging takes into account the number of samples belonging to each category.

The metrics are calculated using the following formulas:

**Accuracy:**

$$
Accuracy = \frac{\text{Number of correct predictions}}{\text{Total number of predictions}}
$$

**Precision:**

$$
Precision = \frac{TP}{TP + FP}
$$

**Recall:**

$$
Recall = \frac{TP}{TP + FN}
$$

**F1-score:**

$$
F1 = 2 \cdot \frac{Precision \cdot Recall}{Precision + Recall}
$$

Where:
- TP: True Positives.
- FP: False Positives.
- FN: False Negatives.

For Macro averaging, the metric is calculated independently for each category and then averaged:

$$
Metric_{macro} = \frac{1}{K} \sum_{i=1}^{K} Metric_i
$$

For Weighted averaging, each category contributes proportionally to its number of samples:

$$
Metric_{weighted} = \sum_{i=1}^{K} \frac{n_i}{N} Metric_i
$$

Where K is the number of categories, n_i is the number of samples belonging to category i, and N is the total number of samples.

#### Joint Metrics (Exact Classification)

In addition to evaluating the two levels independently, the model is assessed using joint metrics. These consider the combination of Level 1 and Level 2 labels as a single classification target.

A prediction is considered correct only when both the main category and its corresponding subcategory match the ground-truth labels.

The same metrics are calculated on the combined Level 1–Level 2 labels:

- **Exact Accuracy:** Measures the proportion of articles for which both classification levels are correctly predicted.
- **Exact Recall:** Measures the model's ability to correctly identify each combination of categories. Both Macro and Weighted Recall are considered.
- **Exact F1-score:** Evaluates the balance between Precision and Recall across the combined category pairs, using both Macro and Weighted averaging.

The exact metrics follow the same formulas described above, but operate on the combined Level 1–Level 2 labels rather than on each level independently.

This provides a stricter assessment of the model's performance, ensuring that a prediction is considered fully correct only when the entire hierarchical classification matches the original dataset.

### Results

| Evaluation Level | Accuracy | Macro Recall | Macro F1-score | Weighted F1-score |
|---|---:|---:|---:|---:|
| Level 1 | 0.8727 | 0.8767 | 0.8759 | 0.8721 |
| Level 2 | 0.7289 | 0.7290 | 0.7156 | 0.7156 |
| Joint Exact | 0.7184 | 0.4864 | 0.4847 | 0.7159 |

<p align="center">
  <img src="../../reports/models/bert_uncased/metrics_summary.png" alt="Overall evaluation results of the Logistic Regression model" width="750">
  <br>
  <em>Figure 1. Overall evaluation results of the Logistic Regression model.</em>
</p>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="../../reports/models/bert_uncased/confusion_matrix_level_1.png" alt="Confusion matrix for the main categories (Level 1)" width="100%">
      <br>
      <em>Figure 2. Confusion matrix for the main categories (Level 1).</em>
    </td>
    <td align="center" width="50%">
      <img src="../../reports/models/bert_uncased/confusion_matrix_level_2.png" alt="Confusion matrix for the subcategories (Level 2)" width="100%">
      <br>
      <em>Figure 3. Confusion matrix for the subcategories (Level 2).</em>
    </td>
  </tr>
</table>

#### Summary

BERT achieves the strongest performance in predicting the main news category (Level 1), with an Accuracy of 0.8727 and a Macro F1-score of 0.8759. Its performance decreases at the subcategory level (Level 2), where it achieves an Accuracy of 0.7289 and a Macro F1-score of 0.7156. This difference suggests that identifying specific topics is more challenging than distinguishing broader news categories.

When considering both classification levels simultaneously, BERT achieves a Joint Exact Accuracy of 0.7184, meaning that both the main category and the corresponding subcategory are correctly predicted for approximately 71.84% of the test articles. The Joint Exact Macro F1-score is 0.4847, considerably lower than the weighted F1-score of 0.7159, indicating variations in performance across category-subcategory combinations.

Overall, BERT demonstrates strong performance in identifying general news topics, while distinguishing between more specific and semantically related subcategories remains more challenging.

## Environmental Impact

<!-- Total emissions (in grams of CO2eq) and additional considerations, such as electricity usage, go here. Edit the suggested text below accordingly -->

## CO₂ Emission Related to Experiments

Experiments were conducted using a private infrastructure, which has a carbon efficiency of **0.432 kgCO₂eq/kWh**. A cumulative of **1 hour** of computation was performed on hardware of type **RTX 2080** (TDP of 215 W).

Total emissions are estimated to be **0.09 kgCO₂eq**, of which **0%** were directly offset.

<!-- Uncomment if you bought additional offsets:
XX kg CO₂eq were manually offset through [Offset Provider](link).
-->

Estimations were conducted using the [Machine Learning Impact Calculator](https://mlco2.github.io/impact#compute) presented in [Lacoste et al. (2019)](#references).

### References

Lacoste, A., Luccioni, A., Schmidt, V., & Dandres, T. (2019). *Quantifying the Carbon Emissions of Machine Learning*. arXiv preprint arXiv:1910.09700.

## Technical Specifications [optional]

### Model Architecture and Objective

The model is based on Google's bert-base-uncased architecture, a bidirectional Transformer encoder pre-trained on large-scale text corpora. It consists of 12 Transformer encoder layers, 768 hidden dimensions, and 12 attention heads, with approximately 110 million parameters.


<p align="center">
    <img src="asset/bert_architecture.png" alt="FastAPI application interface for news classification" width="750">
    <br>
    <em>Bert Architecture</em>
</p>


The pre-trained BERT encoder is fine-tuned for hierarchical news classification. Its architecture consists of three main components:

- BERT Encoder: Processes the tokenized title and article content, capturing contextual relationships between words and generating contextualized text representations.

- Pooling and Dropout: The pooled output representation (pooler_output) is extracted from the encoder and passed through a dropout layer with a probability of 0.2 to reduce overfitting.

- Classification Heads: Two independent linear layers process the shared representation. The first predicts the main news category (category_level_1), while the second predicts the corresponding subcategory (category_level_2

### Compute Infrastructure

The model was trained locally on a personal workstation equipped with an NVIDIA GPU. GPU acceleration was used through PyTorch and CUDA to speed up the fine-tuning process.

#### Hardware

- **GPU:** NVIDIA GeForce RTX 3060 (6 GB VRAM)
- **CPU:** Intel Core i7-11800H
- **System RAM:** 16 GB

#### Software

- **Operating System:** Ubuntu 26.04 LTS
- **Programming Language:** Python 3.11
- **Deep Learning Framework:** PyTorch
- **NLP Library:** Hugging Face Transformers
- **GPU Acceleration:** CUDA
- **Model Architecture:** BERT-base-uncased

## Citation

**BibTeX:**

```bibtex
@inproceedings{devlin2019bert,
  title={BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding},
  author={Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina},
  booktitle={Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies},
  volume={1},
  pages={4171--4186},
  year={2019},
  publisher={Association for Computational Linguistics},
  doi={10.18653/v1/N19-1423}
}
```

**APA:**

Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, 4171–4186. https://doi.org/10.18653/v1/N19-1423

## Glossary 

<!-- If relevant, include terms and calculations in this section that can help readers understand the model or model card. -->


- **Exact Accuracy (Joint Exact Accuracy):** Measures the percentage of samples for which the model correctly predicts both `category_level_1` and `category_level_2` simultaneously.


## Model Card Authors

Napoli Fabian

## Model Card Contact

f.napoli5@studenti.uniba.it

