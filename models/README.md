# models/

Everything the app loads, written by `scripts/prepare_embeddings.py` and `train.py`.

| File | What it is | Size |
|---|---|---|
| `glove50_100k.npz` | GloVe 6B 50-d vectors for the 100,000 most frequent words (+ 57 Banking77 words), float16 | 10 MB |
| `lstm_v2.npz` | Emojifier-V2 weights: two LSTM layers (128 units) + output layer, plus `max_len` | 0.9 MB |
| `tfidf_baseline.npz` | TF-IDF vocabulary, idf weights and logistic-regression coefficients | 2.8 MB |
| `softmax_v1.npz` | Emojifier-V1 softmax layer (77 × 50) | 47 KB |
| `results.json` | Every measured number shown in the app and README: per-engine accuracy, thresholds, threshold curves, learning curve, LSTM training history, examples, ensemble weight and McNemar test | 38 KB |

The combined engine has no file of its own: it averages `lstm_v2` and `tfidf_baseline` with the weight stored in `results.json` (`models.ensemble.lstm_weight`).
