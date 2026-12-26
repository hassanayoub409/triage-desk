# Triage Desk

A desktop app that reads a customer-support message, sends it to the team that should answer it, flags fraud and security cases as urgent, and passes the messages it isn't sure about to a person. Built on 13,083 real banking support queries (Banking77). It compares the word-embedding and LSTM models from DeepLearning.AI's *Sequence Models* course against a tuned keyword baseline, and reports honestly which works best.

![Routing a message: the team, the intent, how confident the router is, and which words drove the decision](assets/screenshots/route.png)

## The problem

A support inbox gets free-text messages: *"I topped up with my card but the balance hasn't changed"*, *"there's a payment on my statement I never made"*. Someone has to read each one and forward it to the right team before anyone can start helping. Routing them automatically saves that step, but only if:

1. **it's right**, because a misrouted message waits in the wrong queue;
2. **it knows when it isn't sure**, so those messages go to a person instead of guessing;
3. **urgent cases jump the queue**, like a stolen card or a payment the customer didn't make;
4. **the team can add new request types** without waiting for a full retraining.

Triage Desk does all four. Banking77's 77 intents are grouped into 8 teams: Cards; Fraud & security (urgent); Card payments & refunds; Transfers; Top-ups; Cash & ATM; Exchange & currencies; Identity & account.

## What the app does

| | |
|---|---|
| **Route a message.** Type or paste a message, or pick an example; it routes as you type. You see the team, the intent, the router's confidence against the "send to a person" threshold (drag it to trade automation for safety), the other likely intents, and a second opinion from the other engines. **Why it went there** shades the message's own words by how much each one drove the decision. | ![](assets/screenshots/route_urgent.png) |
| **Inbox.** Route a whole CSV at once (a 60-message sample is included). Filter by team, by *needs a person* or by *urgent*, and export the routed file. If the CSV has the correct intents, the app scores itself. Double-click a row to see its explanation. | ![](assets/screenshots/inbox.png) |
| **Teach a new intent.** Give a name, a team and a few example messages. The trained LSTM is frozen and only its output layer is retrained (transfer learning), so it takes seconds. Then try it on phrasings it hasn't seen, plus control messages that should *not* land there. | ![](assets/screenshots/teach.png) |
| **How well it works.** Everything below, inside the app: accuracy per engine and per team, the learning curve, the automation-vs-accuracy trade-off, and examples. Charts show values on hover. | ![](assets/screenshots/results.png) |

## Results

All numbers are on Banking77's official **test set** (3,080 messages no model saw during training or tuning). Hyperparameters, early stopping, the ensemble weight and the thresholds were all chosen on a separate validation split (10% of the training data).

| Engine | Intent (of 77) | Right team | Threshold | Auto-routed | …of those, right team |
|---|---|---|---|---|---|
| **LSTM + TF-IDF combined** (default) | **90.4%** | **96.6%** | 36% | **97.8%** | 97.9% |
| TF-IDF + logistic regression (baseline) | 89.1% | 95.9% | 42% | 93.4% | 98.3% |
| LSTM (Emojifier-V2) | 86.2% | 94.6% | 82% | 95.4% | 97.0% |
| Word-vector average (Emojifier-V1) | 77.7% | 89.1% | 98% | 50.9% | 99.0% |

Each threshold is the lowest confidence at which auto-routed messages reach 97% team accuracy on validation. Below it, a message goes to a person.

![Full results page](assets/screenshots/results_full.png)

**What I found:**

- **The keyword baseline is hard to beat.** Banking77's intents differ by specific words ("pending" vs "failed", "top up" vs "transfer"). TF-IDF over words and word pairs matches them exactly and beats both course models on its own.
- **The course lesson didn't hold here.** The assignment shows that averaged GloVe vectors generalise well from little data. Against a tuned keyword model on this task they don't: the word average is weaker at *every* training size, including 5 examples per intent (45% vs 55%). Averaging blurs exactly the words that separate intents.
- **The LSTM reads words in order and needs more data.** It's the weakest model with 5 examples per intent (30%), ties the word average at 20, and with all the data reaches 86.2%. That's far better than the average, but still below TF-IDF.
- **They make different mistakes, so the best router uses both.** Averaging the two models' probabilities (20% LSTM) beats TF-IDF alone. It fixes 94 test messages the baseline gets wrong and breaks 54, which is statistically significant (exact McNemar test, p = 0.001). At its threshold it handles 97.8% of messages automatically and sends the other 2.2% to a person.

| Labelled examples per intent | 5 | 10 | 20 | 50 | all (≈116) |
|---|---|---|---|---|---|
| TF-IDF baseline | 54.9% | 67.8% | 77.6% | 85.2% | 89.1% |
| Word average (V1) | 45.2% | 57.0% | 64.6% | 73.4% | 77.7% |
| LSTM (V2) | 30.4% | 53.8% | 64.5% | 79.6% | 86.2% |

<sub>Intent accuracy on the test set. TF-IDF and V1 are averaged over 3 random subsets; the LSTM is one run per size.</sub>

## How it works

```
message ─► tokenise ─► GloVe 50-d word vectors ─┬─► average ─► softmax ................ Emojifier-V1
           (contractions,  (100k-word vocabulary)│
            "topup"→"top up")                    └─► LSTM(128) ─► LSTM(128) ─► softmax  Emojifier-V2 ─┐
                       └─► TF-IDF (words + word pairs) ─► logistic regression .......... baseline ──┤
                                                                                                    ▼
                         77 intent probabilities ◄── 0.2 × LSTM + 0.8 × TF-IDF (combined) ◄─────────┘
                                   │
                                   ▼
          sum per team ─► most likely team ─► confidence ≥ threshold ? auto-route : send to a person
```

- **Models from the assignment.** `sentence_to_avg`, `sentences_to_indices`, `pretrained_embedding_layer` and `Emojify_V2` follow the course exercises. Two deliberate changes are documented in the code. V1 trains with vectorised mini-batch Adam (the exercise's per-example loop takes hours on 10,000 sentences × 77 classes); the original `model()` is kept for reference and tested. V2 pads sentences at the *front*, so the final LSTM state comes right after the last real word. Keras masking would be the alternative, but in Keras 3 the mask doesn't survive the Dropout between the two LSTMs.
- **Routing by team, not by intent.** The app adds up the probabilities of all intents in each team and routes to the strongest team. "Card arrival 30% + card delivery estimate 30%" is a confident Cards case, even though no single intent is.
- **Knowing when to ask a person.** The threshold is calibrated on validation data (see Results). The *How much can be automated safely?* chart shows the whole trade-off for each engine.
- **Explanations.** Each word is removed in turn and the drop in the chosen intent's probability is measured (occlusion). This works the same way for every engine, the combined one included.
- **No TensorFlow in the app.** The LSTM forward pass and the TF-IDF scorer are re-implemented in NumPy from the exported weights (matching Keras to within 1.3 × 10⁻⁶ and scikit-learn exactly on accuracy). The app needs only NumPy, Matplotlib and PyQt6.
- **Teaching an intent.** The frozen LSTM turns each message into a 128-number summary. A new row is added to the output layer and only that layer is fine-tuned on Banking77 plus the new examples. Each retraining takes about 2 s, after a one-time ~15 s pass over the training data. On 5 hand-written paraphrases of a "savings and interest" intent it routes 3 to the new team and leaves both control messages alone. That's an illustration, not a benchmark. An earlier version that retrained the word-average model instead managed 1 of 5.

## Get it running

The trained models are included (13 MB in `models/`), so no training is needed.

```bash
git clone https://github.com/hassanayoub409/triage-desk.git
cd triage-desk
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m app
```

Python 3.9 to 3.12. PyQt6 is pinned to 6.8, the newest version with wheels for macOS 12 on Intel Macs; on newer systems any recent PyQt6 works.

### Retraining (optional)

```bash
pip install -r requirements-train.txt
python scripts/prepare_embeddings.py   # downloads GloVe (66 MB), writes models/glove50_100k.npz
python train.py                        # about 30 min on a laptop CPU, including the learning curve
python train.py --reuse                # re-evaluate the saved models without retraining
python -m pytest -q                    # 15 tests
python -m app --screenshots assets/screenshots   # regenerate the README images
```

Or open `notebooks/train_on_colab.ipynb` in Google Colab, run all cells, and unzip the downloaded `trained_models.zip` into `models/`.

## Project structure

```
app/                      PyQt6 desktop app (python -m app)
  main_window.py          header, engine picker, tabs
  route_tab.py            route one message + explanation
  inbox_tab.py            route a CSV, filter, export
  teach_tab.py            teach a new intent (runs on a worker thread)
  results_tab.py          metrics and charts (Matplotlib)
  engines.py              loads the trained routers
  theme.py, widgets.py    colours, stylesheet, small widgets
  screenshots.py          renders the README images
triage/                   the machine-learning code (no GUI)
  text.py                 tokenisation matched to GloVe
  embeddings.py           GloVe loading / compact vocabulary
  softmax_v1.py           Emojifier-V1 (assignment exercises 1-2) + fast trainer
  lstm_v2.py              Emojifier-V2 (exercises 3-5) + NumPy forward pass
  tfidf.py                TF-IDF baseline, exported and scored in NumPy
  ensemble.py             probability averaging
  router.py               intents -> team decision, threshold, word influence
  queues.py               the 77 intents grouped into 8 teams
  teach.py                transfer learning for new intents
  data.py, paths.py
train.py                  trains and evaluates everything, writes models/results.json
scripts/prepare_embeddings.py
notebooks/train_on_colab.ipynb
data/banking77/           the dataset (CC BY 4.0), see SOURCE.md
data/sample_inbox.csv     60 test messages for the Inbox demo
models/                   trained weights, vocabulary and measured results
tests/                    pytest
```

## Limitations

- **One bank, one domain.** Banking77 comes from one online bank's customers and is English only. Other banks' products and wording would need retraining, and a real deployment would need new data and its own calibration.
- **One training run per model.** The learning curve uses 3 runs for TF-IDF and the word average, but only one for the LSTM. Differences under about a point shouldn't be over-read.
- **GloVe 6B dates from 2014**, so newer words like *cryptocurrency* are mapped by hand in `text.py`, and misspellings are mostly lost (0.5% of Banking77's word occurrences fall outside the 100k vocabulary).
- **Thresholds assume Banking77's mix of requests.** They were calibrated on a validation split drawn from the same distribution. An inbox with a different share of each team should be re-checked on its own data.
- **Modern transformer models do better on Banking77.** Fine-tuned BERT-style models report around 93% intent accuracy. This project is about building and honestly evaluating the course's models in a usable tool, not about state-of-the-art accuracy.

## Data and acknowledgments

- **Banking77:** I. Casanueva, T. Temčinas, D. Gerz, M. Henderson, I. Vulić (2020), *Efficient Intent Detection with Dual Sentence Encoders*, ACL NLP4ConvAI workshop. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), included unmodified in `data/banking77/`.
- **GloVe:** J. Pennington, R. Socher, C. D. Manning (2014), *GloVe: Global Vectors for Word Representation*. Public Domain Dedication and License; downloaded from the gensim-data mirror. `models/glove50_100k.npz` holds the 100,000 most frequent words (plus 57 Banking77 words) as float16.
- **LSTM:** S. Hochreiter, J. Schmidhuber (1997), *Long Short-Term Memory*.
- The approach comes from the *Emojify* assignment in the **Sequence Models** course of the **Deep Learning Specialization by DeepLearning.AI on Coursera**. The functions marked as assignment exercises follow that notebook's structure. No course datasets, images or other materials are included, and all rights to the course materials remain with DeepLearning.AI and Coursera. This project is not affiliated with or endorsed by either.

## License

Code: MIT, see [LICENSE](LICENSE). Data: see the licences above.
