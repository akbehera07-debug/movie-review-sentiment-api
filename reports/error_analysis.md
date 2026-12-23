# Baseline error analysis

The TF-IDF model gets 419 of 4,958 test reviews wrong: 247 negative reviews called positive and 172 positive reviews called negative. The full list is in `errors_baseline.csv`, most confident mistakes first.

## Negation

Reviews in the top quarter for negation words have a lower error rate (7.1%) than the rest (8.9%). This does not show that the model understands negation. A full review usually has many other sentiment words, which can outvote a misread phrase.

The short probes show the weakness, with 3 of 6 correct. "This is not a bad film at all" is called negative with high confidence, probably because "bad" and "not" both lean negative.

## Sarcasm

The model gets 4 of 6 sarcastic probes right. Most of those contain a give-away such as "waste" or "cliche", so the score likely overstates how well it reads sarcasm. It misses "I loved the part where it finally ended."

The test set has no sarcasm labels, so there is no error rate for sarcasm on real reviews.

## Long reviews

Reviews over 400 words have the lowest error rate (6.8%), against 9.5% for 151 to 400 words. A bag of words gets more evidence from a longer text. DistilBERT reads a limited number of tokens, so compare this row again after training it.

## Mixed opinions

Several confident mistakes praise one thing and criticise another, or use negative words as praise (a comedy called "stupid" and then recommended). The probes agree: 1 of 4 mixed sentences is correct. Word counts carry no sense of which clause holds the verdict.

## Label noise

Some of the most confident "mistakes" look like wrong labels. One review opens "this is a great movie" and repeats it at the end, yet is labelled negative. Another gives a personal rating of 10/10 and is also labelled negative (it may be ironic). Accuracy on this dataset is therefore capped somewhat below 100%. How many labels are wrong has not been counted.
