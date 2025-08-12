# Domain Name Suggestion LLM — AI Engineer Homework

## Project Overview

This project develops a fine-tuned open-source language model (TinyLLaMA 1.1B Chat) to generate domain name suggestions from business descriptions. It focuses on:

* Synthetic dataset creation with diverse business categories
* Iterative fine-tuning using LoRA
* Automated evaluation via a local heuristic “LLM-as-a-judge” framework
* Edge case discovery and analysis
* Safety guardrails to block inappropriate content
* Optional API deployment (not included here)


## Repository Contents

* **dataset.ipynb**
  Creates the initial synthetic dataset used for fine-tuning the model.

  * Starts with a simple, manually crafted dataset with clear examples.
  * Implements automated generation of 500 diverse examples, covering multiple business categories.
  * Uses curated keywords and popular TLDs to generate realistic domain names.

* **finetuned\_tinyllama.ipynb**
  Fine-tunes the TinyLLaMA 1.1B Chat model on the synthetic dataset using LoRA.

  * Loads pretrained model and tokenizer, prepares for k-bit training.
  * Configures LoRA parameters (rank=8, alpha=32, dropout=0.05).
  * Trains for 5 epochs with batch size 4 and learning rate 2e-4.
  * Saves the fine-tuned model and tokenizer and compresses the output directory for easy storage.

* **evaluation.ipynb**
  Implements an automated evaluation framework to assess domain suggestion quality.

  * Uses simple heuristic scoring based on relevance to business description, domain length, and originality.
  * Extracts generated domains using regex patterns.
  * Filters out domain names containing sensitive or inappropriate terms.
  * Generates domain name suggestions using the fine-tuned model on test business descriptions.
  * Scores and annotates domain suggestions with qualitative comments (e.g., “Good fit”).
  * Saves evaluation results in JSONL format for easy review.


## Setup and Installation

1. Environment requirements:

   * Python >= 3.8
   * GPU with CUDA recommended

2. Install dependencies:

   ```bash
   pip install torch transformers datasets accelerate peft
   pip install git+https://github.com/huggingface/trl.git
   ```

3. Organize your workspace and dataset paths accordingly (example: `/content/drive/MyDrive/Ai engineer test/`).

4. Run notebooks in order:

   1. `dataset.ipynb`
   2. `finetuned_tinyllama.ipynb`
   3. `evaluation.ipynb`


## Methodology

* **Dataset**: Created a synthetic dataset covering categories like Food, Technology, Pets, Finance, Travel, and Education. Domain names combine keywords and common TLDs.
* **Model Fine-tuning**: Leveraged LoRA to efficiently fine-tune TinyLLaMA 1.1B Chat for 5 epochs, improving domain suggestion relevance.
* **Evaluation**: Developed a local heuristic judge scoring domain relevance, length, originality, and filtering out unsafe suggestions.
* **Safety**: Implemented filtering of sensitive or inappropriate content via keyword blocking.


## Evaluation Notes

For cost and reproducibility reasons, I used a local heuristic judge instead of a hosted LLM like GPT-4o, which can provide more advanced semantic and safety evaluations but requires API access and incurs costs.

Sample evaluation output highlights good model performance on general business types (e.g., organic coffee shop) with mostly “Good” or “Excellent” fit scores, and identifies weaker performance on specialized categories (e.g., veterinary clinic), guiding iterative improvements.


## Results Summary

* The fine-tuned model generates mostly coherent and relevant domain suggestions.
* The heuristic judge enables systematic and reproducible quality evaluation.
* Safety filters effectively block inappropriate content.
* Identified failure modes will drive future dataset augmentation and scoring refinements.


## Future Work and Recommendations

* Explore integration of hosted LLMs (e.g., GPT-4o) for richer evaluation.
* Augment dataset diversity and edge cases.
* Experiment with alternative fine-tuning strategies and hyperparameters.
* Develop a lightweight API for production deployment.


## Contact

Kawtar Mahrek 
kawtar.mahrek@gmail.com
+33749809209