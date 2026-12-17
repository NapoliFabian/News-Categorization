---
# For reference on model card metadata, see the spec: https://github.com/huggingface/hub-docs/blob/main/modelcard.md?plain=1
# Doc / guide: https://huggingface.co/docs/hub/model-cards
{{ card_data }}
---

# Model Card for KNN

<!-- Provide a quick summary of what the model is/does. -->

This model is a multi-class text classification model implemented using the Scikit-learn library. It is designed to automatically classify news articles by predicting their corresponding category and subcategory based on their textual content.

## Model Details

### Model Description

The model uses Scikit-learn's K-Nearest Neighbors (KNN) algorithm to classify news articles based on their textual content. It predicts both the main category and its corresponding subcategory by identifying the most similar articles in the training dataset and using their labels to determine the classification.

News titles and contents are transformed into numerical features using TF-IDF vectorization. The model uses cosine distance to identify the five nearest neighbors for each article. Their contributions are weighted according to their distance, meaning that closer neighbors have a greater influence on the final prediction.

This approach enables the automatic classification of news articles at two different levels, providing a structured and hierarchical categorization of the news.

- **Developed by:** Napoli Fabian
- **Model type:** K-Nearest Neighbors (KNN)
- **Language(s) (NLP):** English
- **License:** Not specified

## Uses


### Direct Use

<!-- This section is for the model use without fine-tuning or plugging into a larger ecosystem/app. -->

The model is designed to automatically classify news articles based on their main category and corresponding subcategory. It can be integrated into a news application through an API, allowing articles to be classified in real time as they are received.

This makes it easier to organize news content and provide users with features such as category-based filtering and personalized news feeds. By automating the classification process, the model helps reduce manual work, improve content organization, and deliver a better user experience.

### Downstream Use [optional]

<!-- This section is for the model use when fine-tuned for a task, or when plugged into a larger ecosystem/app -->

The model can be integrated into a larger news management system through an API, where its predictions can be used by other application components to organize and manage news content.

The predicted categories can support downstream functionalities such as news filtering, content grouping, personalized recommendations, and the delivery of relevant articles based on user's interests. This allows the classification model to act as a component within a broader news platform, rather than as a standalone tool.

### Out-of-Scope Use

<!-- This section addresses misuse, malicious use, and uses that the model will not work well for. -->

The model is intended exclusively for news categorization and should not be used for tasks such as fake news detection, sentiment analysis, or assessing the credibility and factual accuracy of news articles.

It should also not be used to make decisions based solely on its predictions, as classification results may not always be accurate. The model is designed to work with English-language news articles and may produce unreliable results when applied to other languages or text domains that differ significantly from its training data.

## Bias, Risks, and Limitations

<!-- This section is meant to convey both technical and sociotechnical limitations. -->

The model's performance depends heavily on the quality, diversity, and distribution of the training data. If certain topics or categories are overrepresented, the model may develop a bias towards them, potentially leading to less accurate predictions for underrepresented categories.

Since the model relies on TF-IDF features, it learns to associate specific words and expressions with particular news categories. While this can be effective when categories have distinct vocabularies, classification becomes more challenging when different categories share similar terminology or cover overlapping topics. In these cases, the model may struggle to identify the correct category based solely on textual features.

Another limitation concerns the evolution of language and news content over time. New terms, expressions, and emerging topics may not be represented in the original training data. As a result, the model may become less effective at recognizing and classifying newer types of content, particularly when the vocabulary associated with existing categories changes.

Furthermore, KNN may struggle to capture complex linguistic patterns and contextual relationships, as TF-IDF does not fully represent the semantic meaning of words or their context within a sentence. The model is also trained exclusively on English-language news articles, so its predictions may be unreliable when processing texts in other languages.



### Recommendations

<!-- This section is meant to convey recommendations with respect to the bias, risk, and technical limitations. -->

The model should be periodically evaluated using representative and up-to-date data to identify potential biases and changes in classification performance. Particular attention should be given to underrepresented categories and to cases where different categories share similar vocabulary.

To maintain reliable performance over time, the training dataset should be regularly updated with new articles, emerging topics, and evolving terminology. Retraining the model when significant changes in news content or vocabulary occur can help reduce the impact of vocabulary drift.

Finally, the model should only be used with English-language news articles and for its intended purpose of news categorization.



## How to Get Started with the Model

To use the model, make sure that the required dependencies are installed and that the trained model, TF-IDF vectorizers, and label mappings are available in their respective directories.

The model can be used directly from the command line by providing the model type, the news title, and its content:

```bash
python src/models/inference.py \
    --model-type "knn" \
    --title "Example news article title" \
    --content "Example news article content..."
```

The script automatically preprocesses the input text, extracts TF-IDF features from the title and content, and uses the trained classifier to predict the corresponding news category and subcategory.

The predictions are then decoded into their original labels and displayed in the terminal.

The model can be accessed through a web application powered by FastAPI, which provides a graphical interface for submitting news articles and obtaining their predicted categories.

To start the application locally, run the following command from the project's root directory:
```bash
python -m uvicorn news_categorization.api.app:app --reload
```

Once the server is running, the graphical interface is available at:

http://127.0.0.1:8000/ui

From the interface, users can enter a news article's title and content, select the model, and submit the text to receive the predicted main category and corresponding subcategory.

Application interface:
<p align="center">
  <img src="asset/ui_api.png" alt="Overall evaluation results of the Logistic Regression model" width="750">
  <br>
  <em>Figure 1 UI Api interface for model usage</em>
</p>

## Training Details

### Training Data

The model was trained using the **MN-DS (Multilabeled News Dataset)**, introduced by Alina Petukhova and Nuno Fachada in their paper *"MN-DS: A Multilabeled News Dataset for News Articles Hierarchical Classification"*.

The dataset contains 10,917 English-language news articles published between January and December 2019, collected from 215 different media sources. It was created using articles from the NELA-GT-2019 dataset and manually annotated according to the IPTC NewsCodes Media Topic taxonomy.

Each article was assigned a category at two hierarchical levels: 17 general categories at Level 1 and 109 more specific categories at Level 2. The annotation process involved examining the articles and their content to identify the most appropriate topic, assigning each article to a single Level 2 category within the taxonomy. The corresponding Level 1 category represents its broader classification.

**Original paper:** [MN-DS: A Multilabeled News Dataset for News Articles Hierarchical Classification](https://arxiv.org/abs/2212.12061)

**Dataset source:** [MN-DS on Zenodo](https://zenodo.org/records/7394851)


### Training Procedure

<!-- This relates heavily to the Technical Specifications. Content here should link to that section when it is relevant to the training procedure. -->

#### Preprocessing [optional]


The data preparation process consists of three main steps:

1. **Text Normalization**: News titles and article contents are cleaned by converting text to lowercase, removing HTML tags, URLs, punctuation, and special characters, and normalizing whitespace. Stopword removal and lemmatization are also applied to reduce vocabulary size while retaining the most relevant information for classification.

2. **Train-Test Split**: The dataset is divided into training and test sets using stratified sampling based on category_level_2. This approach helps preserve the distribution of the more specific categories across both sets, while also maintaining the distribution of their corresponding Level 1 categories. A fixed random seed is used to ensure reproducibility.

3. **TF-IDF Vectorization**: Textual features are extracted separately from news titles and article contents using two independent TF-IDF vectorizers. The resulting feature matrices are then concatenated into a single representation, which is passed to the classifier for training and prediction

#### Training Hyperparameters

- **Training regime:** Not applicable (instance-based learning; no iterative parameter optimization).
- **Number of neighbors (`n_neighbors`):** 5
- **Neighbor weighting (`weights`):** Distance-based (`distance`)
- **Distance metric (`metric`):** Cosine
- **Search algorithm (`algorithm`):** Brute-force

#### Speeds, Sizes, Times [optional]

<!-- This section provides information about throughput, start/end time, checkpoint size if relevant, etc. -->


| Metric | Value |
| :--- | :--- |
| **Evaluation duration** | `2.0 min` |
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
| Level 1 | 0.7761 | 0.7769 | 0.7776 | 0.7753 |
| Level 2 | 0.6209 | 0.6208 | 0.6115 | 0.6116 |
| Joint Exact | 0.6071 | 0.2928 | 0.2961 | 0.6140 |


<p align="center">
  <img src="../../reports/models/knn/metrics_summary.png" alt="Overall evaluation results of the Logistic Regression model" width="750">
  <br>
  <em>Figure 1. Overall evaluation results of the Logistic Regression model.</em>
</p>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="../../reports/models/knn/confusion_matrix_level_1.png" alt="Confusion matrix for the main categories (Level 1)" width="100%">
      <br>
      <em>Figure 2. Confusion matrix for the main categories (Level 1).</em>
    </td>
    <td align="center" width="50%">
      <img src="../../reports/models/knn/confusion_matrix_level_2.png" alt="Confusion matrix for the subcategories (Level 2)" width="100%">
      <br>
      <em>Figure 3. Confusion matrix for the subcategories (Level 2).</em>
    </td>
  </tr>
</table>

#### Summary

The KNN model achieves an accuracy of 77.61% on Level 1 classification and 62.09% on Level 2 classification. The corresponding weighted F1-scores are 0.7753 and 0.6116, respectively, indicating better performance in predicting the main news category than its subcategory.

The Joint Exact Accuracy is 60.71%, meaning that both hierarchical categories are correctly predicted simultaneously for approximately 6 out of 10 articles. Overall, the model provides reasonable classification performance, although its ability to distinguish between more specific news categories remains limited.


## Environmental Impact

<!-- Total emissions (in grams of CO2eq) and additional considerations, such as electricity usage, go here. Edit the suggested text below accordingly -->
## Environmental Impact

<!-- Total emissions (in grams of CO2eq) and additional considerations, such as electricity usage, go here. Edit the suggested text below accordingly -->
Experiments were conducted using a private infrastructure, which has a carbon efficiency of 0.432 kgCO$_2$eq/kWh. A cumulative of 1 hours of computation was performed on hardware of type Intel Xeon E5-2650 (TDP of 105W).

Total emissions are estimated to be 0.04 kgCO$_2$eq, of which 0 percent were directly offset.

Estimations were conducted using the Machine Learning Impact Calculator presented in:

Lacoste, A., Luccioni, A., Schmidt, V., & Dandres, T. (2019). Quantifying the Carbon Emissions of Machine Learning. arXiv preprint arXiv:1910.09700.


## Glossary 

<!-- If relevant, include terms and calculations in this section that can help readers understand the model or model card. -->


- **Exact Accuracy (Joint Exact Accuracy):** Measures the percentage of samples for which the model correctly predicts both `category_level_1` and `category_level_2` simultaneously.



## Model Card Authors

Napoli Fabian

## Model Card Contact

f.napoli5@studenti.uniba.it
