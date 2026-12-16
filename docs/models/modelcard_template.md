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

The model uses Scikit-learn's K-Nearest Neighbors (KNN) algorithm to classify news articles based on their textual content. It predicts both the main category and its corresponding subcategory by identifying the most similar articles in the training dataset and assigning categories based on their neighbors' labels.

News titles and contents are transformed into numerical features using TF-IDF vectorization. These representations allow the model to measure similarities between articles and identify the nearest neighbors in the feature space.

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
![alt text](image.png)


## Training Details

### Training Data

<!-- This should link to a Dataset Card, perhaps with a short stub of information on what the training data is all about as well as documentation related to data pre-processing or additional filtering. -->

{{ training_data | default("[More Information Needed]", true)}}

### Training Procedure

<!-- This relates heavily to the Technical Specifications. Content here should link to that section when it is relevant to the training procedure. -->

#### Preprocessing [optional]

{{ preprocessing | default("[More Information Needed]", true)}}


#### Training Hyperparameters

- **Training regime:** {{ training_regime | default("[More Information Needed]", true)}} <!--fp32, fp16 mixed precision, bf16 mixed precision, bf16 non-mixed precision, fp16 non-mixed precision, fp8 mixed precision -->

#### Speeds, Sizes, Times [optional]

<!-- This section provides information about throughput, start/end time, checkpoint size if relevant, etc. -->

{{ speeds_sizes_times | default("[More Information Needed]", true)}}

## Evaluation

<!-- This section describes the evaluation protocols and provides the results. -->

### Testing Data, Factors & Metrics

#### Testing Data

<!-- This should link to a Dataset Card if possible. -->

{{ testing_data | default("[More Information Needed]", true)}}

#### Factors

<!-- These are the things the evaluation is disaggregating by, e.g., subpopulations or domains. -->

{{ testing_factors | default("[More Information Needed]", true)}}

#### Metrics

<!-- These are the evaluation metrics being used, ideally with a description of why. -->

{{ testing_metrics | default("[More Information Needed]", true)}}

### Results

{{ results | default("[More Information Needed]", true)}}

#### Summary

{{ results_summary | default("", true) }}

## Model Examination [optional]

<!-- Relevant interpretability work for the model goes here -->

{{ model_examination | default("[More Information Needed]", true)}}

## Environmental Impact

<!-- Total emissions (in grams of CO2eq) and additional considerations, such as electricity usage, go here. Edit the suggested text below accordingly -->

Carbon emissions can be estimated using the [Machine Learning Impact calculator](https://mlco2.github.io/impact#compute) presented in [Lacoste et al. (2019)](https://arxiv.org/abs/1910.09700).

- **Hardware Type:** {{ hardware_type | default("[More Information Needed]", true)}}
- **Hours used:** {{ hours_used | default("[More Information Needed]", true)}}
- **Cloud Provider:** {{ cloud_provider | default("[More Information Needed]", true)}}
- **Compute Region:** {{ cloud_region | default("[More Information Needed]", true)}}
- **Carbon Emitted:** {{ co2_emitted | default("[More Information Needed]", true)}}

## Technical Specifications [optional]

### Model Architecture and Objective

{{ model_specs | default("[More Information Needed]", true)}}

### Compute Infrastructure

{{ compute_infrastructure | default("[More Information Needed]", true)}}

#### Hardware

{{ hardware_requirements | default("[More Information Needed]", true)}}

#### Software

{{ software | default("[More Information Needed]", true)}}

## Citation [optional]

<!-- If there is a paper or blog post introducing the model, the APA and Bibtex information for that should go in this section. -->

**BibTeX:**

{{ citation_bibtex | default("[More Information Needed]", true)}}

**APA:**

{{ citation_apa | default("[More Information Needed]", true)}}

## Glossary [optional]

<!-- If relevant, include terms and calculations in this section that can help readers understand the model or model card. -->

{{ glossary | default("[More Information Needed]", true)}}

## More Information [optional]

{{ more_information | default("[More Information Needed]", true)}}

## Model Card Authors [optional]

{{ model_card_authors | default("[More Information Needed]", true)}}

## Model Card Contact

{{ model_card_contact | default("[More Information Needed]", true)}}
