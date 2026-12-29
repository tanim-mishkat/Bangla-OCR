# Bangla OCR benchmark: results

Four OCR systems on the same Bangla images: Tesseract 5.4, EasyOCR 1.7.2, a version of EasyOCR
fine-tuned for this project, and Gemini (`gemini-3.5-flash-lite`).

## Main results

- **Historical print is still hard.** The best system, Gemini, gets 16% of characters wrong on
  historical book pages, against 1.6% on synthetic modern lines.
- **Fine-tuning on synthetic text did not carry over.** It cut the error rate on synthetic lines
  by 87% (0.030 to 0.004), but on historical print the change was from 0.170 to 0.164, which is
  not a clear improvement.
- **Gemini has the lowest error rate on historical print, but its mistakes are harder to spot.**
  About a third of its wrong words are other real Bangla words (15% for the other systems), and it
  writes text where there is none.

![Character error rate of the four systems on the same 582 images](results/cer_sample.png)

Character error rate (CER) is the number of character edits needed to turn the output into the
correct text, divided by the length of the correct text. Lower is better. Brackets are 95%
confidence intervals.

| CER, same 582 images | Synthetic lines | Historical print |
|---|---|---|
| Tesseract | 0.056 [0.036, 0.078] | 0.303 [0.197, 0.483] |
| EasyOCR | 0.029 [0.022, 0.037] | 0.220 [0.174, 0.276] |
| EasyOCR fine-tuned | 0.007 [0.003, 0.012] * | 0.218 [0.167, 0.286] |
| Gemini | 0.016 [0.010, 0.023] | 0.160 [0.087, 0.293] |

\* Trained on the same five fonts and image effects as these test lines (the texts differ), so
this score has a home advantage. Historical print is the fair test of the fine-tuned model.

## Data

| Test source | Images | What it is |
|---|---|---|
| Synthetic lines | 1,569 (314 texts) | Wikipedia sentences in 5 fonts, clean, mildly or heavily degraded |
| Historical print | 677 (52 pages) | Text regions from [REID2019](https://doi.org/10.23636/1168), British Library |

- Historical print is only ever used for testing. No setting was tuned on it.
- No text appears in more than one of train, validation and test.
- Gemini was limited by its free daily quota, so it read a fixed random sample of 582 images
  (300 synthetic, 282 historical) that was chosen before any test call. The other systems were run
  on everything and are compared with Gemini on the same 582.
- Intervals resample whole texts or whole pages, because images of one text or page are not
  independent. Two systems are compared image by image, and a difference is called "clear" when
  its 95% interval excludes zero.

## Fine-tuning: before and after

![Character error rate of the local systems on all 2,246 test images](results/cer_full.png)

All 2,246 test images:

| CER | Before | After | Difference | Clear? |
|---|---|---|---|---|
| Synthetic lines | 0.030 | 0.004 | -0.026 [-0.029, -0.024] | yes |
| Historical print | 0.170 | 0.164 | -0.006 [-0.012, 0.001] | no |

**Method.** The image part of the network (44M parameters) was frozen. Only the sequence and
output layers (9.5M) were trained, on 11,715 synthetic lines, for 4 epochs at each of three
learning rates fixed in advance. The best validation score picked the model, which then read the
test set once. Freezing let the image features be computed once, so everything ran on a laptop
CPU in a little over two hours.

**What it learned.** On synthetic lines, punctuation errors fell from 582 to 46. The original model
often read the full stop । as `|`, `/` or `!`.

**What carried over to historical print, and what did not:**

| Change in historical print errors | Before | After |
|---|---|---|
| Vowel signs wrong or missing | 1,349 | 965 |
| Punctuation wrong or missing | 1,110 | 766 |
| Consonants wrong or missing | 560 | 629 |
| Extra characters inserted | 922 | 1,333 |

Old habits went away (the vowel sign া read as ী: 179 to 1), but new ones came (া read as ।: 2 to
115; more spaces inside faded words). 36 of 52 pages improved and 16 got worse. The likely reason
is that the training images never show worn type, old letter shapes or ink damage, and the frozen
image part could not adapt to them. This experiment did not test that explanation.

## Gemini compared with the others

On the shared sample, difference in CER (negative means Gemini is better):

| Gemini minus | Synthetic lines | Historical print |
|---|---|---|
| Tesseract | -0.040 [-0.062, -0.019], clear | -0.143 [-0.218, -0.089], clear |
| EasyOCR | -0.013 [-0.021, -0.005], clear | -0.060 [-0.144, 0.048], not clear |
| EasyOCR fine-tuned | +0.009 [0.004, 0.015], clear | -0.058 [-0.153, 0.054], not clear |

**The scoring rules matter here.** On one historical page Gemini correctly transcribes printed rows
of dots that the reference text leaves out. Extra dots, mostly from that page, make up 24% of its
historical errors. Two extra
scoring rules check this. Both were added after the first scores were seen, so treat them as
supporting evidence only:

| Gemini minus EasyOCR | Synthetic lines | Historical print |
|---|---|---|
| Ignoring rows of dots | -0.013, clear | -0.096 [-0.152, -0.039], clear |
| Letters and digits only | -0.002 [-0.010, 0.005], not clear | -0.076 [-0.134, -0.026], clear |

So Gemini probably is better than EasyOCR at reading historical print, while its lead on synthetic
lines is mostly punctuation and spacing.

**Its errors look right.** Share of wrong words that are real Bangla words, which a spell checker
would not catch:

| | Synthetic lines | Historical print |
|---|---|---|
| Tesseract | 14% | 15% |
| EasyOCR | 12% | 15% |
| EasyOCR fine-tuned | 23% (only 22 wrong words) | 15% |
| Gemini | 36% | 34% |

EasyOCR returned nothing for 17% of the historical images. Gemini never did. For one image
containing only a row of dots, it returned a complete sentence about the 1971 war that is nowhere
on the page.

## Where every system fails

- **Page numbers:** CER of about 0.9 or higher for all four. The images are tiny, often about two
  characters.
- **Conjuncts (যুক্তাক্ষর)** are the largest or second-largest group of letter errors for all four
  systems on historical print.
- **Heavy degradation** hurts Tesseract most: CER 0.155, against 0.019 on clean lines. It returned
  nothing for 11% of those images.

## Speed and cost

| | Median time per image | Cost |
|---|---|---|
| Tesseract | 0.1 s | free, local CPU |
| EasyOCR, both versions | 0.4 to 0.5 s | free, local CPU |
| Gemini | 2.6 s per API call | $0.37 per 1,000 images at paid prices (free tier used here) |

Runs were timed on different days on one laptop, so small gaps mean nothing.

## Which one to use

- **Modern, clean text:** EasyOCR. Fine-tuning pays off when the training images look like the
  real ones.
- **Historical print:** Gemini, with a person checking the output, because its errors read
  naturally and it can invent text for images without any.
- **Private or offline documents:** EasyOCR, since the images never leave the machine.

## Limitations

- The fine-tuned model is one training run with one random seed. The intervals do not include
  seed-to-seed variation.
- Gemini gives different answers to the same image. On 30 validation images read twice, 8 outputs
  changed and CER was 0.016 and then 0.023. The test result is a single run.
- Gemini's training data is unknown and may include the public sources used here.
- The historical sample shared with Gemini has only 20 pages, so its intervals are wide.
- Synthetic test lines are not real scans, and images are cropped lines or regions. Finding text on
  a full page was not tested.
- The historical reference texts contain mistakes. At least one word is wrong, one label is broken,
  and rows of dots are transcribed on some pages but not others.
- Tesseract and EasyOCR were told whether an image is a line or a block. Gemini was not.
- On historical print the fine-tuned model sometimes writes আ as two characters (অ + া). It looks
  identical but counts as an error. Correcting it would change CER from 0.164 to 0.163.

## Next steps

1. Train on images that look like old print: worn type, older typefaces, ink bleed.
2. Unfreeze the image part of the network, which needs a GPU, and repeat with several seeds.
3. Correct the historical labels found to be wrong and publish a new dataset version.

Every number above comes from [results/tables.md](results/tables.md), which
`scripts/final_report.py` generates, or from [PROGRESS.md](PROGRESS.md). The
[README](README.md) explains how to reproduce them.
