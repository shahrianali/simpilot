# Two-minute demonstration

Prepare the grouped concrete CSV with the commands in [the real-data example](../examples/concrete/README.md). Start the local Django server and worker using [the workbench guide](workbench.md), or open the screenshots and recorded summary for a walkthrough.

| Time | Show | Explain |
| --- | --- | --- |
| 0:00–0:25 | Import the grouped CSV and show its source | I-Cheng Yeh’s 1,030 measured concrete observations come from UCI. Predict compressive strength in MPa for a previously unseen formulation at a known age. |
| 0:25–0:50 | Column roles and frozen specification | The seven ingredient amounts and age are inputs. Strength is the target. Use mixture_id solely for grouping so observations of one formulation at different ages stay together. |
| 0:50–1:10 | Configure and queue a development run | Use seeds 11, 29, 47, 71 and 101, split seed 4101, 20 initial labels, batches of 10 and a total of 100. Both policies get the same initial conditions. |
| 1:10–1:40 | Open the completed comparison | At 100 labels, mean validation MAE was 7.1873 MPa under random sampling and 8.4301 under disagreement. Read other budgets from the curve. This split does not establish a universal policy ranking. |
| 1:40–2:00 | Open the report and verified ZIP | Show the histories, split, configuration and metrics. Reproduce the development bundle with the command below. Test labels for the concrete benchmark remain sealed. |

![Frozen concrete specification shown by the workbench](screenshots/frozen-concrete.png)

```bash
.venv/bin/python -m simpilot reproduce --bundle artifacts/concrete-dev --out artifacts/concrete-repeat
```

The bundle path above matches the CLI instructions for the real-data example. A downloaded web bundle needs to be extracted first. For a relocated CSV, pass `--data artifacts/m7-source/concrete-grouped.csv`; reproduction checks the recorded SHA-256 before fitting.
