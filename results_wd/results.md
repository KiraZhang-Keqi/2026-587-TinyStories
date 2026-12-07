| model | layers x width | learned numbers | non-emb. | steps | tokens | val loss (nats/token) | bits per byte | claude: grammar | claude: consistency | claude: creativity | claude: coherent |
|---|---|---|---|---|---|---|---|---|---|---|---|
| m20 | 10 x 384 | 19.47M | 17.70M | 11709 | 767M | 1.1063 | 0.4028 | 7.82 [7.60, 8.02] | 5.10 [4.70, 5.52] | 5.16 [4.90, 5.40] | 0.68 [0.54, 0.80] |
| m20_wide | 4 x 576 | 18.58M | 15.93M | 27804 | 1822M | 1.0705 | 0.3897 | - | - | - | - |
| m20_deep | 18 x 288 | 19.25M | 17.93M | 15051 | 986M | 1.0871 | 0.3958 | - | - | - | - |

Notes: val loss and bits per byte are over the full TinyStoriesV2 val split (eval_bpb.py). Judge scores are means over the scored stories with 95% bootstrap intervals; 'coherent' is the fraction judged coherent.
