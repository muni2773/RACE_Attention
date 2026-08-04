# Checkpoints

These `.pt` files are trained model checkpoints from the notebooks in this
directory (`notebooks/*.ipynb`, `LanguageTrain.py`). They're too large for a
normal git push (`lm_race.pt` alone is 239MB, over GitHub's 100MB per-file
limit), and this repo is a public fork — GitHub blocks new Git LFS uploads to
public forks entirely, so LFS isn't an option here either. They're hosted
instead on OCI Object Storage, publicly readable, no credentials needed.

Base URL: `https://objectstorage.us-ashburn-1.oraclecloud.com/n/idr5qsmifndm/b/race-attention-checkpoints/o/`

| File | Size | MD5 | URL |
|---|---|---|---|
| `classifier_race.pt` | 53.3 MB | `601e98ee7259131b7a19fd20d947bd51` | [download](https://objectstorage.us-ashburn-1.oraclecloud.com/n/idr5qsmifndm/b/race-attention-checkpoints/o/classifier_race.pt) |
| `lm_angular.pt` | 89.2 MB | `28ac838841128eba9624904cbe140ee2` | [download](https://objectstorage.us-ashburn-1.oraclecloud.com/n/idr5qsmifndm/b/race-attention-checkpoints/o/lm_angular.pt) |
| `lm_gpt.pt` | 89.2 MB | `d9135d708f745062ef77747394785892` | [download](https://objectstorage.us-ashburn-1.oraclecloud.com/n/idr5qsmifndm/b/race-attention-checkpoints/o/lm_gpt.pt) |
| `lm_race.pt` | 238.6 MB | `83e132d282263aa5e5043be1180a8dd7` | [download](https://objectstorage.us-ashburn-1.oraclecloud.com/n/idr5qsmifndm/b/race-attention-checkpoints/o/lm_race.pt) |
| `vit_race.pt` | 14.7 MB | `92c69d03ee3959820aecadcc5dfceef5` | [download](https://objectstorage.us-ashburn-1.oraclecloud.com/n/idr5qsmifndm/b/race-attention-checkpoints/o/vit_race.pt) |

## Fetch all of them

```bash
cd notebooks/checkpoints
for f in classifier_race.pt lm_angular.pt lm_gpt.pt lm_race.pt vit_race.pt; do
  curl -LO "https://objectstorage.us-ashburn-1.oraclecloud.com/n/idr5qsmifndm/b/race-attention-checkpoints/o/$f"
done
```

Verify after download:

```bash
md5sum classifier_race.pt lm_angular.pt lm_gpt.pt lm_race.pt vit_race.pt
```
