# Area Forecast

A spatio-temporal graph neural network that forecasts how many incidents to expect in each area of a city next week,
flags the areas with the highest forecasts, and shows how far to trust it.

It implements the system proposed in *Context-Independent Spatio-Temporal GNNs for Predictive Analytics: An Application
to Crime Hotspot Forecasting in Imus, Cavite*.

> **The Imus records in this repository are synthetic.** The barangay boundaries are real, but no public
> barangay-level crime data for Imus was found, so the incidents are computer-generated. Accuracy is measured on real
> police records from Chicago instead. Nothing here is a finding about Imus.

## What it found

Tested on 2025 records for Chicago's 77 community areas: four kinds of property crime, one week ahead. The models learned
from 2018 to 2023 and were tuned on 2024. The model, the hotspot rule and the split were fixed before any 2025 score was
read.

| Method | MAE | RMSE | Hit rate | PAI | GNN's MAE minus this, 95% interval | |
|---|--:|--:|--:|--:|---|---|
| GNN, edges shuffled | 4.19 | 5.88 | 33.6% | 2.47 | +0.023 [−0.004, +0.057] | Too close to call |
| GNN, edges removed | 4.21 | 5.87 | 33.6% | 2.47 | +0.002 [−0.034, +0.039] | Too close to call |
| **GNN** | 4.21 | 5.89 | 33.6% | 2.47 | | |
| Random forest | 4.25 | 5.91 | 33.6% | 2.47 | −0.034 [−0.101, +0.023] | Too close to call |
| MLP | 4.28 | 5.95 | 33.6% | 2.47 | −0.061 [−0.125, −0.004] | GNN better |
| Holt-Winters | 4.73 | 7.00 | 33.6% | 2.47 | −0.513 [−0.654, −0.359] | GNN better |
| Trailing mean | 4.87 | 7.03 | 33.7% | 2.47 | −0.659 [−1.117, −0.244] | GNN better |
| Last week | 5.45 | 7.55 | 33.3% | 2.46 | −1.238 [−1.371, −1.099] | GNN better |

**The graph model forecasts counts well, but the graph is not the reason.**

- It beats the averages, Holt-Winters and the MLP. It ties with a random forest.
- Removing the links between neighbours changes nothing measurable.
- Every method picks nearly the same hotspots. The same few areas lead every week, so a plain average finds them too.

**Is the graph part broken, then?** No. The same code was run on simulated counts where the neighbour effect is known:

| Neighbour effect built into the data | MAE with links minus without, 95% interval | Change | Detected? |
|---|---|--:|---|
| Strong | −0.320 [−0.409, −0.236] | −4.8% | Yes |
| Moderate | −0.012 [−0.029, +0.004] | −0.5% | No |
| None | +0.002 [−0.011, +0.013] | +0.1% | No |

So the model uses neighbours when they matter a lot, and it doesn't invent an effect when there is none. An effect of
moderate size can go undetected, so Chicago may have a small one that this test can't see. The strong control was added
after the moderate one came back unclear.

These results describe Chicago. Imus has smaller areas and fewer incidents, and only real Imus records can say whether
the graph helps there. Full scores are in [`results/`](results).

## Run it

You need Python 3.10 or later and Node 22.12 or later. No GPU is required.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
npm --prefix frontend ci && npm --prefix frontend run build
uvicorn app:app --app-dir backend
```

Open <http://127.0.0.1:8000>. Both examples open already trained. To use your own records, choose **Add data**; see
[data/README.md](data/README.md) for what the files need.

```bash
python -m pytest backend/tests                            # tests
PYTHONPATH=backend python -m stgnn.benchmark              # reproduce every number above
npm --prefix frontend run dev                             # interface with live reload (keep the server running)
```

There is no login. Run it on your own machine, and do not expose it to a network while it holds real records.

## How it works

| Step | What happens | Code |
|---|---|---|
| Ingest | Records become counts per area and period. Only the chosen columns are read. Unmatched rows are counted and reported. | [`ingest.py`](backend/stgnn/ingest.py) |
| Graph | Areas that share a border are linked, using shapes alone. | [`graph.py`](backend/stgnn/graph.py) |
| Features | The last 12 periods, the trailing yearly mean, the same season last year, and time of year. | [`features.py`](backend/stgnn/features.py) |
| Model | A GRU reads each area's history, two GATv2 layers pass messages between neighbours, and a Poisson loss fits the counts. | [`model.py`](backend/stgnn/model.py) |
| Compare | Trailing mean, last period, Holt-Winters, random forest and MLP, on the same split and inputs. | [`baselines.py`](backend/stgnn/baselines.py) |
| Judge | MAE, RMSE, hit rate, PAI and F1, with block-bootstrap intervals. | [`metrics.py`](backend/stgnn/metrics.py) |

**Context independence** is a property of the code: the network has no per-area weights, so the same weights run on any
map. The tests check this. It is not a claim that a model trained in one city is accurate in another.

### Choices the study left open

| Question | Choice | Why |
|---|---|---|
| What is a hotspot? | The top 10% of areas by count in each period. The same rule is used for every method and for what really happened. | A fixed share matches a fixed capacity to respond, and it can't be tuned to favour one model. |
| Which period? | Week by default; day and month are available. | Follows Marzan et al. (2017). The app shows how sparse each option is before you train. |
| What is an edge? | A shared border longer than a corner touch. | Needs only a map file. |
| How is it tested? | Train, then validate, then test, in date order. | No future record can inform an earlier forecast. A test scrambles the future and checks that forecasts don't move. |

### Differences from the study's plan

- **Storage is local files, not Firebase**, and there is no sign-in. Firebase needs your own project and an approved data
  handling plan. All storage goes through [`store.py`](backend/stgnn/store.py), so that is the one file to replace.
- **Accuracy is measured on Chicago**, because Imus records need authorization.

## Limits

- Counts show what was reported, not what happened. Reporting and patrol patterns shape them.
- "Flagged" is a ranking of forecasts, not a judgement of a place or anyone in it. Sending patrols to flagged areas can
  raise reports there and feed back into the next forecast.
- Attention weights show what the model weighed. They do not show that one area affects another.
