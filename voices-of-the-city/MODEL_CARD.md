# Model Card: Voices of the City topic router

**Model.** Multilingual sentence embeddings + logistic regression, 7 topics.
**Intended use.** Suggest a queue for a hotline message in en, ru, kk, tr, de. A human decides.
**Out of scope.** Urgency or emergency detection, decisions about a person, other languages, mixed-language or slang-heavy text.
**Data.** SIB-200 (translated news/wiki sentences, 7 topics). It is NOT real citizen messages.

**Test accuracy:** 0.821 (95% bootstrap intervals below)

| Language | Accuracy [95% CI] |
|---|---|
| de | 0.853 [0.804, 0.902] |
| en | 0.858 [0.804, 0.907] |
| kk | 0.691 [0.632, 0.755] |
| ru | 0.848 [0.794, 0.897] |
| tr | 0.853 [0.804, 0.897] |

| Fairness gap (max - min over languages) | Value [95% CI] |
|---|---|
| accuracy_gap | 0.167 [0.113, 0.240] |
| equal_opportunity_gap | 0.591 [0.375, 0.786] |
| demographic_parity_gap | 0.069 [0.039, 0.113] |

**Mitigation.** Per-language mean centering; alpha chosen on dev = 0.0. The API needs `lang` to apply it.
**Limitations.** Translated text is cleaner than real messages; small test set (204 sentences per language); labels come from English and are copied to translations.
**Risks.** A misrouted health message is delayed. Keep a manual queue for low-confidence predictions (< 0.5).
**Monitoring.** PSI and KS on confidence and novelty, see README. Retrain or roll back on alert.
