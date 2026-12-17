---
language:
  - en
license: cc-by-4.0
pretty_name: MN-DS News Classification
size_categories:
  - 10K<n<100K
task_categories:
  - text-classification
tags:
  - news
  - news-classification
  - hierarchical-classification
  - natural-language-processing
  - english
---

# MN-DS News Classification

## Dataset Description

MN-DS is a multilabeled news dataset developed for hierarchical news classification. It consists of English-language news articles, each annotated with two levels of categorization: a main category (`category_level_1`) and its corresponding subcategory (`category_level_2`).

The dataset is derived from news articles collected through NELA-GT-2019, with annotations based on the IPTC NewsCodes Media Topic taxonomy. This hierarchical structure makes it suitable for studying how machine learning models identify both broad news topics and more specific subjects within them.

## Dataset Structure

Each record represents a news article and includes the following information:

- `data_id`: Dataset-specific article identifier.
- `id`: Original article identifier.
- `date`: Date associated with the article.
- `source`: News outlet or publisher.
- `title`: Article title.
- `content`: Main text of the article.
- `author`: Article author.
- `url`: Link to the original article.
- `published`: Original publication timestamp.
- `published_utc`: Publication timestamp in UTC.
- `collection_utc`: Timestamp indicating when the article was collected, in UTC.
- `category_level_1`: Main news category.
- `category_level_2`: Corresponding news subcategory.

## Dataset Use

The dataset is primarily intended for supervised text classification, with a particular focus on hierarchical news categorization. It can be used to train and evaluate machine learning and deep learning models designed to automatically assign news articles to predefined categories.

Its two-level annotation scheme also makes it possible to assess model performance at different levels of specificity, from broad news topics to more detailed subcategories.

## Intended Limitations

The dataset consists exclusively of English-language news articles, and its category distribution may be imbalanced. These characteristics should be taken into account when training and evaluating classification models.

In particular, models trained on this dataset may not generalize equally well to other languages, domains, or news sources that are not adequately represented in the original collection. Their performance should therefore be validated before applying them to substantially different data.

## Source

Petukhova, A., & Fachada, N. (2023). MN-DS: A Multilabeled News Dataset for News Articles Hierarchical Classification. *Data, 8*(5), 74.

https://doi.org/10.3390/data8050074