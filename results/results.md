| model | layers x width | learned numbers | non-emb. | steps | tokens | val loss (nats/token) | bits per byte | claude: grammar | claude: consistency | claude: creativity | claude: coherent |
|---|---|---|---|---|---|---|---|---|---|---|---|
| m1 | 6 x 96 | 1.11M | 0.66M | 58622 | 3842M | 1.5919 | 0.5795 | 5.46 [5.14, 5.78] | 2.18 [1.94, 2.48] | 3.42 [3.16, 3.68] | 0.04 [0.00, 0.10] |
| m5 | 5 x 256 | 5.11M | 3.93M | 32432 | 2125M | 1.2298 | 0.4477 | 6.96 [6.62, 7.30] | 3.78 [3.36, 4.24] | 4.44 [4.22, 4.66] | 0.28 [0.16, 0.40] |
| m20 | 10 x 384 | 19.47M | 17.70M | 11709 | 767M | 1.1063 | 0.4028 | 7.82 [7.60, 8.02] | 5.10 [4.70, 5.52] | 5.16 [4.90, 5.40] | 0.68 [0.54, 0.80] |
| m90 | 12 x 768 | 88.49M | 84.95M | 3509 | 230M | 1.1397 | 0.4149 | 7.54 [7.26, 7.80] | 4.38 [3.96, 4.82] | 4.68 [4.42, 4.94] | 0.46 [0.32, 0.60] |

llama2.c models on the same val text:

| model | learned numbers | vocab | val loss (nats/token) | tokens per byte | bits per byte |
|---|---|---|---|---|---|
| stories260K | 0.26M | 512 | 1.3110 | 0.4861 | 0.9195 |
| stories15M | 15.19M | 32000 | 1.0390 | 0.2663 | 0.3991 |
| stories42M | 41.69M | 32000 | 0.8487 | 0.2663 | 0.3260 |
| stories110M | 109.53M | 32000 | 0.7410 | 0.2663 | 0.2846 |

Notes: val loss and bits per byte are over the full TinyStoriesV2 val split (eval_bpb.py). Judge scores are means over the scored stories with 95% bootstrap intervals; 'coherent' is the fraction judged coherent.
